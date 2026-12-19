import { VOXEL_GRID } from "./voxel-volume";

export const FULLSCREEN_VERTEX = /* glsl */ `
out vec2 vUv;
void main() {
  vUv = position.xy * 0.5 + 0.5;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}
`;

const COMMON = /* glsl */ `
precision highp float;
precision highp int;
uniform highp sampler3D uVolume;
uniform vec3 uGridOrigin;
// Centre of the voxel window in world x/z. The water surface is bounded by the
// window, so it has to travel with it instead of staying at the world origin.
uniform vec2 uWaterCenter;
uniform vec3 uCamPos;
uniform vec3 uCamForward;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec2 uRenderSize;
uniform float uTanHalfFov;
uniform float uAspect;
uniform float uTime;
uniform float uWaveAmp;
// Weather, smoothed on the CPU so a mode switch fades instead of snapping. Both are
// 0 in the default Nắng mode, and every effect they gate returns its input unchanged
// at 0, so the sunny picture is the picture this shader produced before they existed.
uniform float uRainFactor;
uniform float uWindFactor;

const ivec3 GRID = ivec3(${VOXEL_GRID.x}, ${VOXEL_GRID.y}, ${VOXEL_GRID.z});
const float PI = 3.14159265358979;
const float TORCH_FLAME_RADIUS = 0.34;
const float WATER_HALF_EXTENT = 36.0;
const float SHADOW_EPSILON = 0.005;
// Two cloud decks, in world height. The low one is cumulus: it builds vertically, it
// is the deck that throws a shadow on the ground, and it closes over completely when
// it rains. The high one is a cirrus veil, thin enough to see through and mostly
// interesting while the sun is low.
const float LOW_BOTTOM = 85.0;
const float LOW_TOP = 135.0;
const float HIGH_BOTTOM = 185.0;
const float HIGH_TOP = 215.0;
// How much a fully dense block of each deck removes from a ray crossing it. Over the
// 50-block low layer that is an optical depth of 3: opaque head-on, thin enough that a
// grazing view still shows the deck build up toward the horizon. A tenth as much for
// the veil above it, so the sky still shows through a cirrus streak.
const float LOW_EXTINCTION = 0.06;
const float HIGH_EXTINCTION = 0.022;
// Fourteen samples per deck, front to back, with the offset described on marchDeck.
const float DECK_STEPS = 14.0;
// Coarse steps over-count the light a slab returns, so the layer is summed with the
// exact single-scattering term and needs this much brightness back to match the look
// the march had before (measured on an offline port: 1.9 puts the mean sky luma within
// 5% of the single layer the accepted build shipped with).
const float CLOUD_SCATTER_GAIN = 1.9;
// Drift is a ground speed in blocks per second, converted into the noise field's own
// units by each layer's spatial scale. The 0.35 is what keeps a cumulus crossing the
// sky at timelapse rate: the request's 2.8 block/s becomes 0.0073 noise units/s, which
// is the speed the single layer shipped with. The pair also sets how far apart the two
// decks separate over a minute, which is the only cue that one is higher than the other.
const float LOW_DRIFT = 0.0075 * 0.35;
const float HIGH_DRIFT = 0.016 * 0.35;
// The light ray is integrated from the surface up to just inside the low deck -- above
// the flat base, where the billows hang. Stopping at the base alone would copy a cloud's
// outline instead of its softness, and it would lose the shadow of everything that pokes
// above it. No steps past this height: a ray that leaves the deck is out of shade.
const float CLOUD_SHADOW_TOP = 118.0;
const int CLOUD_SHADOW_STEPS = 12;
// The floor of the shade: the sky is still bright under a dense deck, so a cloud costs
// most of the sun rather than all of it.
const float CLOUD_SHADOW_MIN = 0.42;
const float DEPTH_RANGE = 400.0;
const int TORCH_COUNT = 5;

float hash21(vec2 p) {
  vec3 q = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
  q += dot(q, q.yzx + 33.33);
  return fract((q.x + q.y) * q.z);
}

vec2 hash22(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.xx + p3.yz) * p3.zy);
}

float noise2(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  float a = hash21(i);
  float b = hash21(i + vec2(1.0, 0.0));
  float c = hash21(i + vec2(0.0, 1.0));
  float d = hash21(i + vec2(1.0, 1.0));
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

// How far the canopy has slid sideways at this point in the world, in blocks.
// Zero while the wind factor is off, which is what keeps the traversal below exact
// in the sunny mode. The phase runs on world position so neighbouring trees move out
// of step, and on uTime so the motion is a deterministic function of the clock rather
// than a per-pixel sample: the picture moves without ever gaining grain.
vec2 getWindSway(vec3 worldPos) {
  if (uWindFactor <= 0.01) return vec2(0.0);
  float gust = 0.7 + 0.3 * sin(uTime * 0.23 + worldPos.z * 0.04 + worldPos.x * 0.017);
  float phase = worldPos.x * 0.55 + worldPos.z * 0.41 + uTime * 1.7;
  float amp = 0.13 * uWindFactor * gust;
  return vec2(sin(phase), sin(phase * 0.63 + 2.1)) * amp;
}

// The voxel window marks a canopy cell with alpha 254 instead of 255 (see
// buildVoxelWindow), which is the only thing that separates a leaf from a grass block
// once both are packed into the same green.
bool isLeafCell(float alpha) {
  return alpha > 0.9 && alpha < 0.999;
}

void orthonormalBasis(vec3 n, out vec3 tangent, out vec3 bitangent) {
  vec3 helper = abs(n.y) < 0.999 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
  tangent = normalize(cross(helper, n));
  bitangent = cross(n, tangent);
}

vec3 safeDirection(vec3 d) {
  return vec3(
    abs(d.x) < 1e-6 ? (d.x < 0.0 ? -1e-6 : 1e-6) : d.x,
    abs(d.y) < 1e-6 ? (d.y < 0.0 ? -1e-6 : 1e-6) : d.y,
    abs(d.z) < 1e-6 ? (d.z < 0.0 ? -1e-6 : 1e-6) : d.z
  );
}

// A canopy cell that the wind has moved is tested as the box it now occupies, not as the
// box the traversal stepped into. That is the whole trick: a rigid block shifted sideways
// has faces that stay flat, so the silhouette, the lit faces and the shadow it throws all
// move together and the crown simply sways.
//
// The correction that used to live here nudged the hit distance along the *old* face
// normal by dot(offset, n) / dot(rd, n) -- a first-order move whose divisor goes to zero
// on a grazing ray, which is why it had to refuse normals below 0.12 and tore the surface
// apart where it did not: the black waves running across the leaves. Testing the shifted
// slab has no divisor, so no face is refused and none can tear. Returns false when the
// block has slid out of the ray's way, and the traversal walks on to the next cell.
bool leafCellHit(
  vec3 ro, vec3 rd, ivec3 cell, float stepT, vec3 stepNormal, out float hitT, out vec3 hitNormal
) {
  hitT = stepT;
  hitNormal = stepNormal;
  if (uWindFactor <= 0.01) return true;
  // One sway per cell, sampled at its centre: constant across a face, so a crown cannot
  // shear itself, and a function of the clock rather than of the pixel, so a moving frame
  // is the same picture as a settled one.
  vec3 centre = vec3(cell) + 0.5 + uGridOrigin;
  vec2 sway = getWindSway(centre);
  float bob = 0.045 * uWindFactor * sin(centre.x * 0.47 - centre.z * 0.39 + uTime * 2.3);
  vec3 lo = vec3(cell) + vec3(sway.x, bob, sway.y);
  vec3 invD = 1.0 / safeDirection(rd);
  vec3 a = (lo - ro) * invD;
  vec3 b = (lo + 1.0 - ro) * invD;
  vec3 tNear = min(a, b);
  vec3 tFar = max(a, b);
  float tEnter = max(max(tNear.x, tNear.y), tNear.z);
  float tExit = min(min(tFar.x, tFar.y), tFar.z);
  if (tEnter > tExit || tExit < 0.0) return false;
  if (tEnter <= 0.0) return true; // the ray starts inside the moved block: keep this entry
  hitT = tEnter;
  if (tNear.x >= tNear.y && tNear.x >= tNear.z) hitNormal = vec3(-sign(rd.x), 0.0, 0.0);
  else if (tNear.y >= tNear.z) hitNormal = vec3(0.0, -sign(rd.y), 0.0);
  else hitNormal = vec3(0.0, 0.0, -sign(rd.z));
  return true;
}

vec3 rayDirection(vec2 jitteredPixel) {
  vec2 ndc = (jitteredPixel / uRenderSize) * 2.0 - 1.0;
  return normalize(uCamForward + ndc.x * uTanHalfFov * uAspect * uCamRight + ndc.y * uTanHalfFov * uCamUp);
}

// A drop lands in a hashed cell and punches an expanding ring out of it. Which cell,
// and when, comes from hashing the grid rather than from a per-frame sample, so the
// rings stay anchored in the world and a settled frame looks exactly like a moving one.
vec2 rainRippleSlope(vec2 xz) {
  vec2 cell = floor(xz * 1.6);
  vec2 rnd = hash22(cell);
  float phase = fract(uTime * (0.5 + rnd.x * 0.45) + rnd.y);
  vec2 centre = (cell + 0.15 + 0.7 * rnd) / 1.6;
  vec2 d = xz - centre;
  float r = length(d);
  if (r < 1e-5) return vec2(0.0);
  float ring = smoothstep(0.05, 0.0, abs(r - phase * 0.34)) * (1.0 - phase);
  return (d / r) * ring * 0.85;
}

vec3 waterNormal(vec2 xz, float signY) {
  // Wind and rain both roughen the surface: the wave trains run faster and their
  // slopes grow. With both factors at 0 this is the same four-wave sum it always was.
  float tScale = 1.0 + 0.4 * uWindFactor;
  float gain = 1.0 + 0.55 * uWindFactor + 0.45 * uRainFactor;
  float p1 = dot(xz, vec2(0.55, 0.35)) + uTime * 0.9 * tScale;
  float p2 = dot(xz, vec2(-0.32, 0.68)) - uTime * 1.3 * tScale;
  float p3 = dot(xz, vec2(1.15, -0.85)) + uTime * 2.1 * tScale;
  float p4 = dot(xz, vec2(2.3, 1.7)) + uTime * 3.0 * tScale;
  float dhx = (0.33 * cos(p1) - 0.128 * cos(p2) + 0.288 * cos(p3) + 0.276 * cos(p4)) * uWaveAmp * gain;
  float dhz = (0.21 * cos(p1) + 0.272 * cos(p2) - 0.213 * cos(p3) + 0.204 * cos(p4)) * uWaveAmp * gain;
  vec3 n = vec3(-dhx, 1.0, -dhz);
  if (uRainFactor > 0.01) n += vec3(rainRippleSlope(xz) * uRainFactor, 0.0);
  return signY * normalize(n);
}

// Two crossing wave trains focus the light into the net of bright lines that
// dance on a lake floor. Deterministic in uTime, so it matches the rest of the
// renderer: no sampling, no accumulation, every frame is the final picture.
float waterCaustics(vec2 xz) {
  vec2 p = xz * 1.15;
  float t = uTime * 1.1;
  float w1 = sin(p.x * 2.1 + p.y * 1.4 + t) * cos(p.y * 2.3 - p.x * 1.2 - t * 0.85);
  float w2 = sin(p.x * 3.4 - p.y * 2.7 - t * 1.2) * cos(p.y * 3.1 + p.x * 2.5 + t * 0.95);
  float c = abs(w1 + w2) * 0.5;
  return pow(smoothstep(0.35, 0.98, 1.0 - c), 4.0) * 0.25;
}

// Amanatides-Woo 3D Voxel DDA traversal in grid space
bool dda(vec3 origin, vec3 direction, float maxT, out float hitT, out ivec3 hitCell, out vec3 hitNormal, out vec3 hitAlbedo) {
  hitT = 0.0;
  hitCell = ivec3(0);
  hitNormal = vec3(0.0);
  hitAlbedo = vec3(0.0);

  vec3 rd = safeDirection(direction);
  vec3 invD = 1.0 / rd;
  vec3 t0 = (vec3(0.0) - origin) * invD;
  vec3 t1 = (vec3(GRID) - origin) * invD;
  vec3 tNear = min(t0, t1);
  vec3 tFar = max(t0, t1);
  float tEnter = max(max(tNear.x, tNear.y), max(tNear.z, 0.0));
  float tExit = min(min(tFar.x, tFar.y), tFar.z);
  if (tEnter > tExit || tEnter > maxT) return false;

  vec3 entry = origin + rd * tEnter;
  ivec3 cell = clamp(ivec3(floor(entry + rd * 1e-5)), ivec3(0), GRID - 1);
  ivec3 stepI = ivec3(sign(rd));
  vec3 stepF = vec3(stepI);
  vec3 boundary = vec3(cell) + max(stepF, vec3(0.0));
  vec3 tNext = (boundary - origin) * invD;
  vec3 tDelta = abs(invD);

  hitNormal = -sign(rd) * vec3(equal(tNear, vec3(tEnter)));
  if (cell.x >= 0 && cell.y >= 0 && cell.z >= 0 && cell.x < GRID.x && cell.y < GRID.y && cell.z < GRID.z) {
    vec4 first = texelFetch(uVolume, cell, 0);
    if (first.a > 0.5) {
      if (!isLeafCell(first.a)) {
        hitT = tEnter;
        hitCell = cell;
        hitAlbedo = first.rgb;
        return true;
      }
      float boxT; vec3 boxN;
      if (leafCellHit(origin, rd, cell, tEnter, hitNormal, boxT, boxN)) {
        hitT = boxT;
        hitNormal = boxN;
        hitCell = cell;
        hitAlbedo = first.rgb;
        return true;
      }
      // The block swayed out of the way, so for this pixel the cell holds nothing: the
      // walk has to carry on into the next cell. Ending the ray here instead would turn
      // every leaf the wind moves into a hole that shows sky through the ground behind it.
    }
  }

  for (int i = 0; i < 200; i++) {
    if (tNext.x <= tNext.y && tNext.x <= tNext.z) {
      hitT = tNext.x;
      cell.x += stepI.x;
      tNext.x += tDelta.x;
      hitNormal = vec3(-stepF.x, 0.0, 0.0);
    } else if (tNext.y <= tNext.z) {
      hitT = tNext.y;
      cell.y += stepI.y;
      tNext.y += tDelta.y;
      hitNormal = vec3(0.0, -stepF.y, 0.0);
    } else {
      hitT = tNext.z;
      cell.z += stepI.z;
      tNext.z += tDelta.z;
      hitNormal = vec3(0.0, 0.0, -stepF.z);
    }
    if (hitT > tExit || hitT > maxT) return false;
    if (cell.x < 0 || cell.y < 0 || cell.z < 0 || cell.x >= GRID.x || cell.y >= GRID.y || cell.z >= GRID.z) return false;
    vec4 v = texelFetch(uVolume, cell, 0);
    if (v.a > 0.5) {
      if (isLeafCell(v.a)) {
        float boxT; vec3 boxN;
        if (!leafCellHit(origin, rd, cell, hitT, hitNormal, boxT, boxN)) continue;
        hitT = boxT;
        hitNormal = boxN;
      }
      hitCell = cell;
      hitAlbedo = v.rgb;
      return true;
    }
  }
  return false;
}
`;

const SCENE =
  COMMON +
  /* glsl */ `
uniform highp sampler3D uDist;
uniform vec3 uLightDir;
uniform vec3 uLightColor;
uniform float uSunRadius;
uniform vec3 uSkyHorizon;
uniform vec3 uSkyZenith;
uniform vec3 uGroundColor;
uniform float uDayFactor;
uniform float uWaterOn;
uniform float uWaterY;
uniform vec3 uWaterAbsorb;
uniform vec3 uWaterAmbient;
uniform vec3 uTorchPos[5];
uniform vec3 uTorchColor;
uniform vec3 uTorchEmission;
uniform int uMaxBounces;
uniform float uSampleClamp;

struct Hit {
  int kind;
  float t;
  vec3 normal;
  vec3 albedo;
  vec3 emission;
};

// The angular size of the sun drives how wide its penumbra is.
float sunSoftness() {
  return tan(uSunRadius);
}
// One centre ray plus four fixed rim samples inside the sun's angular disc.
// The start point has to clear the surface's own voxel: dda tests the cell it
// enters, so a ray that begins inside that voxel reports a hit at t = 0 and the
// point shades as fully blocked. The offset runs along the surface normal only,
// and grows as the light grazes the surface, because at a shallow angle a small
// normal offset still leaves the origin inside the slab the wall shares with the
// plane it stands on -- that is what carves stripes into vertical faces. Nothing
// shifts along the light ray: every unit of that slides the whole shadow off the
// geometry that casts it and opens a bright seam where a wall meets the ground.
// The five directions are fixed and the result is the raw occlusion ratio, so a
// flat plane gets a flat value: no per-pixel jitter, and no distance-based lift
// to grey out the dark side of a shadow.
float softShadow(vec3 origin, vec3 normal, vec3 dir, float coneAngle, float maxDistance) {
  float ndotl = max(dot(normal, dir), 0.0);
  if (ndotl <= 0.001) return 0.0;

  float bias = mix(0.085, 0.03, ndotl);
  vec3 ro = origin + normal * bias - uGridOrigin;
  ivec3 selfCell = ivec3(floor(origin - normal * 0.05 - uGridOrigin));

  vec3 tAxis, bAxis;
  orthonormalBasis(dir, tAxis, bAxis);
  float radius = clamp(coneAngle * 0.45, 0.002, 0.025);

  float lit = 0.0;
  float hitT; ivec3 cell; vec3 hitN; vec3 hitAlb;

  if (!dda(ro, dir, maxDistance, hitT, cell, hitN, hitAlb) || cell == selfCell) {
    lit += 1.0;
  }

  for (int i = 0; i < 4; i++) {
    float theta = float(i) * 1.57079632679 + 0.39269908169;
    vec3 sampleDir = normalize(dir + (tAxis * cos(theta) + bAxis * sin(theta)) * radius);
    if (!dda(ro, sampleDir, maxDistance, hitT, cell, hitN, hitAlb) || cell == selfCell) {
      lit += 1.0;
    }
  }

  return lit * 0.2;
}

Hit intersectScene(vec3 ro, vec3 rd) {
  Hit hit;
  hit.kind = 0;
  hit.t = 1e9;
  hit.normal = vec3(0.0, 1.0, 0.0);
  hit.albedo = vec3(0.0);
  hit.emission = vec3(0.0);

  float voxelT; ivec3 cell; vec3 voxelNormal; vec3 voxelAlbedo;
  if (dda(ro - uGridOrigin, rd, hit.t, voxelT, cell, voxelNormal, voxelAlbedo)) {
    hit.kind = 1;
    hit.t = voxelT;
    hit.normal = voxelNormal;
    hit.albedo = voxelAlbedo;
  }

  if (uWaterOn > 0.5 && abs(rd.y) > 1e-6) {
    float waterT = (uWaterY - ro.y) / rd.y;
    if (waterT > 1e-4 && waterT < hit.t) {
      vec3 p = ro + rd * waterT;
      if (abs(p.x - uWaterCenter.x) < WATER_HALF_EXTENT && abs(p.z - uWaterCenter.y) < WATER_HALF_EXTENT) {
        hit.kind = 2;
        hit.t = waterT;
        hit.normal = waterNormal(vec2(p.x, p.z), 1.0);
      }
    }
  }

  if (dot(uTorchEmission, vec3(1.0)) > 0.0) {
    for (int k = 0; k < TORCH_COUNT; k++) {
      vec3 oc = ro - uTorchPos[k];
      float b = dot(oc, rd);
      float c = dot(oc, oc) - TORCH_FLAME_RADIUS * TORCH_FLAME_RADIUS;
      float disc = b * b - c;
      if (disc > 0.0) {
        float flameT = -b - sqrt(disc);
        if (flameT > 1e-4 && flameT < hit.t) {
          hit.kind = 3;
          hit.t = flameT;
          hit.emission = uTorchEmission;
        }
      }
    }
  }
  return hit;
}

// Density of the low cumulus deck at a world point. The base is cut flat and the ceiling
// billows, because the two are shaped differently: the floor term switches the cloud on
// over the lowest sixth of the layer, the top term fades it out again at a height that
// follows the same noise that made the blob, so a dense column towers and a thin one
// stays low. The crown relief rides on that same field rather than on a third octave:
// a bounce ray samples this function six times over, and a 15% modulation is far too
// small a feature to pay for a whole extra noise lookup on every one of them. Rain drops
// the coverage threshold under the noise floor, which is what turns scattered pads into
// one continuous sheet.
float lowCloudDensity(vec3 p) {
  float h = (p.y - LOW_BOTTOM) / (LOW_TOP - LOW_BOTTOM);
  if (h < 0.0 || h > 1.0) return 0.0;
  float drift = uTime * mix(2.8, 7.5, uWindFactor) * LOW_DRIFT;
  vec2 uv = p.xz * 0.0075 + vec2(drift, drift * 0.42);
  float fine = noise2(uv * 2.6 + vec2(4.7, 1.3));
  float shape = noise2(uv) * 0.62 + fine * 0.38;
  float coverage = mix(0.5, 0.18, uRainFactor);
  float body = smoothstep(coverage, coverage + 0.26, shape);
  float detail = smoothstep(0.62, 0.98, fine);
  float floorCut = smoothstep(0.0, 0.16, h);
  float topCut = 1.0 - smoothstep(0.34 + 0.46 * shape, 1.0, h);
  return body * floorCut * topCut * mix(1.0, 0.85 + 0.15 * detail, h);
}

// The deck above it: cirrus. Sheared along one axis because the jet stream stretches it
// into filaments, sampled finer so a streak is a few hundred blocks wide instead of a
// thousand, and closed over the middle of the layer only, so it is a veil rather than a
// ceiling. It keeps the same coverage under rain: the low deck hides it anyway.
float highCloudDensity(vec3 p) {
  float h = (p.y - HIGH_BOTTOM) / (HIGH_TOP - HIGH_BOTTOM);
  if (h < 0.0 || h > 1.0) return 0.0;
  float drift = uTime * mix(1.0, 3.0, uWindFactor) * HIGH_DRIFT;
  vec2 uv = vec2(p.x * 0.016, p.z * 0.0045) + vec2(drift, drift * 0.3);
  float wisp = noise2(uv) * 0.55 + noise2(uv * 4.1 + vec2(3.3, 9.7)) * 0.45;
  float body = smoothstep(0.55, 0.9, wisp);
  float edges = smoothstep(0.0, 0.35, h) * (1.0 - smoothstep(0.55, 1.0, h));
  return body * edges;
}

float cloudDensityAt(vec3 p, int layer) {
  return layer == 0 ? lowCloudDensity(p) : highCloudDensity(p);
}

// Fourteen steps through one deck, front to back, with one shadow sample up the light
// direction per step. That second sample is what gives a blob its volume: the far side
// of a bump receives less light than the near side, so the crown reads as round rather
// than as a painted disc, and the belly term is the other half of the same idea -- a
// cumulus foot in its own shade under a crown taking the sun. Beer-Powder stands for
// multiple scattering: a thin slab scatters more light than plain Beer absorption predicts, and
// the powder term is larger the shallower the optical depth is, which is exactly the soft,
// glowing rim a cloud has and a solid ball does not.
//
// Two things keep a deck free of horizontal bands. The march starts at a per-pixel offset
// along the ray: near the horizon one step spans more than the cloud features, so without
// it every neighbouring pixel lands on the same slice and the layer reads as a stack of
// slabs. The offset is hashed from the pixel, never from the clock, because a time term
// makes the whole sky boil between frames -- and the picture while the camera moves has to
// be the picture at rest. Measured on an offline port of this function: a static offset
// leaves the frame-to-frame change of a sky pixel at 0.008 luma, a clocked one at 1.77.
// The other fix is the accumulation itself: the exact single-scattering term, so the sum
// stops caring how the path was divided.
//
// selfShadow switches that second sample off. The cirrus veil and every bounce ray march
// without it: a veil is thin enough that its own shade is invisible, a bounce is already
// smeared by the surface it lands on, and one pixel traces up to six of those.
vec3 marchDeck(
  vec3 d, int layer, float extinction, vec3 tint, float reach, float belly, float forward,
  bool selfShadow, out float coverage
) {
  float bottom = layer == 0 ? LOW_BOTTOM : HIGH_BOTTOM;
  float thickness = (layer == 0 ? LOW_TOP : HIGH_TOP) - bottom;
  coverage = 0.0;
  float tEnter = max((bottom - uCamPos.y) / d.y, 0.0);
  // A horizon ray would otherwise march kilometres of layer; it is saturated long before
  // that, and the loop breaks out on transmittance anyway.
  float tExit = min((bottom + thickness - uCamPos.y) / d.y, tEnter + reach);
  if (tExit <= tEnter) return vec3(0.0);
  float stepLen = (tExit - tEnter) / DECK_STEPS;
  float jitter = hash21(gl_FragCoord.xy);
  vec3 sunDir = normalize(uLightDir);
  vec3 scatter = vec3(0.0);
  float transmittance = 1.0;
  for (int i = 0; i < 14; i++) {
    vec3 p = uCamPos + d * (tEnter + stepLen * (jitter + float(i)));
    float dens = cloudDensityAt(p, layer);
    if (!(dens > 0.002)) continue;
    float lit = 1.0;
    if (selfShadow) {
      float ahead = cloudDensityAt(p + sunDir * stepLen * 2.5, layer);
      lit = mix(0.3, 1.0, 1.0 - clamp(ahead * 1.8, 0.0, 1.0));
    }
    // The foot of a cumulus sits in its own shade. The ramp finishes inside the bottom
    // third of the deck, so the base darkens without dragging the whole mass down with it.
    lit *= mix(belly, 1.0, clamp((p.y - bottom) / thickness * 3.3, 0.0, 1.0));
    float od = dens * extinction * stepLen;
    float powder = mix(1.0, 1.75, exp(-od * 2.0));
    scatter += transmittance * tint * lit * powder * (1.0 + 0.8 * forward) * (1.0 - exp(-od)) * CLOUD_SCATTER_GAIN;
    transmittance *= exp(-od);
    if (transmittance < 0.02) {
      break;
    }
  }
  coverage = 1.0 - transmittance;
  return scatter;
}

// Three taps spread across a deck, summed with the same running transmittance the
// fourteen-step march carries. A bounce ray and a reflection of the sky only need to know
// how much of it is sheeted over, not the shape of the sheet, and a second copy of the march
// inside the recursive bounce put another inlined loop into the call graph the driver has to
// flatten. The taps have to stay thin: the product of the powder term and (1 - exp(-od)) is
// not scale invariant, so one fat slab of the same optical depth reads far brighter than the
// march it replaces (measured: +76% at the zenith against 3% at the horizon).
vec3 deckSample(vec3 d, int layer, vec3 tint, float forward, float belly, out float coverage) {
  float extinction = layer == 0 ? LOW_EXTINCTION : HIGH_EXTINCTION;
  float bottom = layer == 0 ? LOW_BOTTOM : HIGH_BOTTOM;
  float thickness = (layer == 0 ? LOW_TOP : HIGH_TOP) - bottom;
  coverage = 0.0;
  if (d.y <= 0.0) return vec3(0.0);
  float tEnter = max((bottom - uCamPos.y) / d.y, 0.0);
  float tExit = min((bottom + thickness - uCamPos.y) / d.y, tEnter + 2600.0);
  if (tExit <= tEnter) return vec3(0.0);
  // Capped to the thickness of one march step. The reach is the length of the whole deck
  // along a near-horizon ray, so three taps over it are four times fatter than the march's;
  // the powder term below is not scale invariant and the bounce came out brighter than the
  // sky it replaced (measured at 2 degrees elevation under rain: 1.33x, 1.10x capped, and
  // identical above 15 degrees where the deck is nearer than the cap).
  float stepLen = min((tExit - tEnter) / 3.0, (layer == 0 ? 1400.0 : 2600.0) / DECK_STEPS);
  vec3 scatter = vec3(0.0);
  float transmittance = 1.0;
  for (int i = 0; i < 3; i++) {
    vec3 p = uCamPos + d * (tEnter + stepLen * (float(i) + 0.5));
    float od = cloudDensityAt(p, layer) * extinction * stepLen;
    float lit = mix(belly, 1.0, clamp((p.y - bottom) / thickness * 3.3, 0.0, 1.0));
    scatter += tint * transmittance * lit * mix(1.0, 1.75, exp(-od * 2.0)) *
      (1.0 + 0.8 * forward) * (1.0 - exp(-od)) * CLOUD_SCATTER_GAIN;
    transmittance *= exp(-od);
  }
  coverage = 1.0 - transmittance;
  return scatter;
}

vec3 marchClouds(vec3 d, out float cloudMask, bool cheap) {
  cloudMask = 0.0;
  if (d.y <= 0.0) return vec3(0.0);
  vec3 sunDir = normalize(uLightDir);
  float forward = pow(max(dot(d, sunDir), 0.0), 6.0);
  // A ray along the horizon never reaches a deck 85 blocks up, so the fade that hides the
  // seam where a march runs out has to be tied to elevation. Under rain the sheet is
  // required to cover the whole upper hemisphere, so there the fade collapses instead of
  // leaving a clear band above the ground -- that band was the "flat brown patch".
  float horizon = mix(smoothstep(0.02, 0.12, d.y), smoothstep(0.0, 0.015, d.y), uRainFactor);
  // Cream in full day, gold and rose while the sun is low, blue-grey under rain.
  vec3 dayCol = mix(vec3(0.62, 0.66, 0.78), vec3(1.15, 1.12, 1.05), uDayFactor);
  vec3 lowTint = mix(vec3(1.3, 0.72, 0.48), dayCol, smoothstep(0.0, 0.5, uDayFactor));
  lowTint = mix(lowTint, vec3(0.3, 0.35, 0.44), uRainFactor);
  // The veil is lit by what the sun is doing at its own height, which is warmest exactly
  // when it is the only thing left to see: the hour the cumulus is a dark mass and 200
  // blocks up still catches gold and rose.
  vec3 highTint = mix(vec3(1.25, 0.6, 0.72), vec3(0.95, 0.94, 0.98), smoothstep(0.15, 0.55, uDayFactor));
  highTint = mix(highTint, vec3(0.26, 0.3, 0.38), uRainFactor * 0.7);

  float lowCover = 0.0;
  float highCover = 0.0;
  vec3 scatter = (cheap
    ? deckSample(d, 0, lowTint, forward, 0.4, lowCover)
    : marchDeck(d, 0, LOW_EXTINCTION, lowTint, 1400.0, 0.4, forward, true, lowCover)) * horizon;
  float transmittance = 1.0 - lowCover * horizon;
  if (transmittance > 0.02) {
    vec3 veil = cheap
      ? deckSample(d, 1, highTint, forward, 1.0, highCover)
      : marchDeck(d, 1, HIGH_EXTINCTION, highTint, 2600.0, 1.0, forward, false, highCover);
    scatter += veil * transmittance * horizon;
    transmittance *= 1.0 - highCover * horizon;
  }
  // After sunset the sun is under the decks and there is nothing left to light them with,
  // so they have to sink into the night sky rather than keep their daylight colour. The mask
  // fades with them: a band of unlit cloud should not punch a hole in the dark sky either.
  float night = mix(0.08, 1.0, clamp(uDayFactor * 1.8, 0.0, 1.0));
  cloudMask = (1.0 - transmittance) * mix(0.35, 1.0, night);
  return scatter * night;
}

// The shade the low deck throws on the world. The light ray is integrated through the
// deck rather than sampled at one height: a single sample copies a cloud's outline, while
// marching its depth spreads the edge over the distance the billows hang below the base,
// which is the softness that lets a cloud shadow glide across the grass instead of
// snapping from lit to dark in one pixel.
//
// It costs twelve density evaluations, so it is used on the primary surfaces only --
// ground, canopy and the lake -- and not on the indirect bounce, where it would multiply
// the whole frame's cost to change light that has already been scattered once.
float cloudShadowFactor(vec3 worldPos, vec3 sunDir) {
  if (sunDir.y <= 0.02) return 1.0;
  // Inside the deck the ray is not going to leave it, and there the sun is diffuse light
  // anyway. Rain is the same story: the sky is one sheet and the whole world is in shade.
  if (worldPos.y >= CLOUD_SHADOW_TOP || uRainFactor > 0.95) return CLOUD_SHADOW_MIN;
  float span = CLOUD_SHADOW_TOP - worldPos.y;
  float stepLen = span / float(CLOUD_SHADOW_STEPS);
  float dens = 0.0;
  for (int i = 0; i < CLOUD_SHADOW_STEPS; i++) {
    vec3 p = worldPos + sunDir * (stepLen * (float(i) + 0.5));
    dens += lowCloudDensity(p) * 1.3;
  }
  return mix(1.0, CLOUD_SHADOW_MIN, clamp(dens / float(CLOUD_SHADOW_STEPS), 0.0, 1.0));
}

// Distance haze on every surface the primary ray hit. It starts five blocks out, so the
// depth reads inside the distance the terrain window actually covers instead of only at
// the far edge, and it gathers low: the hit point's height above the water line decides
// how thick the veil is, so a ridge stays clear and the valley turns milky. Rain both
// multiplies the density and takes the warmth out of it, but it is kept thin and capped,
// because the storm's own weather is carried by the sheet of cloud above and the drops in
// front of the camera -- a haze that reached full opacity at 40 blocks turned the whole
// rainy world into a white wall with nothing in it.
vec3 applyAtmosphericFog(vec3 color, float dist, vec3 viewDir) {
  float span = max(dist - 5.0, 0.0);
  if (span <= 0.0) return color;
  float height = uCamPos.y + viewDir.y * dist;
  float heightFactor = 1.0 - smoothstep(uWaterY, uWaterY + 26.0, height);
  float density = mix(mix(0.018, 0.032, heightFactor), mix(0.015, 0.026, heightFactor), uRainFactor);
  float f = min(1.0 - exp(-density * span), 0.62);
  vec3 base = mix(uSkyHorizon, uSkyZenith, 0.28);
  float toSun = max(dot(viewDir, normalize(uLightDir)), 0.0);
  vec3 warm = vec3(1.0, 0.55, 0.3) * toSun * 0.3 * uDayFactor;
  vec3 haze = base + warm;
  haze = mix(haze, vec3(0.3, 0.35, 0.42) * (0.25 + 0.75 * uDayFactor), uRainFactor);
  return mix(color, haze, f);
}

vec3 skyRadiance(vec3 d, bool withDisk, bool cheapClouds) {
  if (d.y < 0.0) return uGroundColor;
  float up = clamp(d.y, 0.0, 1.0);
  vec3 c = mix(uSkyHorizon, uSkyZenith, pow(up, 0.5));
  vec3 sunAz = normalize(vec3(uLightDir.x, 0.0, uLightDir.z) + vec3(1e-4));
  vec3 dAz = normalize(vec3(d.x, 0.0, d.z) + vec3(1e-4));
  float toSun = max(dot(dAz, sunAz), 0.0);
  float band = pow(1.0 - up, 7.0);
  c += vec3(1.0, 0.5, 0.3) * band * (0.12 + 0.45 * toSun) * uDayFactor;
  float night = 1.0 - uDayFactor;
  if (night > 0.05) {
    vec2 sc = d.xz / max(d.y, 0.08) * 90.0;
    float h = hash21(floor(sc));
    c += vec3(smoothstep(0.986, 1.0, h)) * night * smoothstep(0.1, 0.5, up) * 0.8;
  }
  // Clouds first, so the disc can be drawn over them and stay readable.
  float cloudMask = 0.0;
  vec3 cloudCol = marchClouds(d, cloudMask, cheapClouds);
  c = c * (1.0 - cloudMask) + cloudCol;
  // The disc is drawn after the cloud layer and only partly dimmed by it, so a
  // band passing in front softens the sun instead of erasing it.
  // uDayFactor is the true sun elevation (clamp(sunDir.y * 2 + 0.2, 0, 1)) while
  // uLightDir is mirrored after sunset so the moon still lights from above, so the
  // elevation gates are expressed through uDayFactor: sunFactor is the requested
  // clamp(elevation * 5 + 0.5, 0, 1), the outer gate elevation > -0.08 is
  // uDayFactor > 0.04, and the disc keeps its own gate at elevation > 0, which is
  // uDayFactor > 0.2. Gating on uLightDir.y instead would paint a warm sun where
  // the moon is.
  float sd = max(dot(d, uLightDir), 0.0);
  float sunFactor = clamp(uDayFactor * 2.5, 0.0, 1.0);
  // Rain hides the sun behind the sheet it just drew: the glow is cut down to the
  // diffuse level rather than removed, so the sky still knows where the light is.
  float haze = mix(1.0, 0.28, uRainFactor);
  if (uDayFactor > 0.04) {
    float ang = max(1.0 - sd, 0.0);
    // The sky is no longer clamped in the ray pass, so these values reach the tone
    // curve as real HDR and roll off on their own. Keep the wide haze small, because
    // a broad term is what turned the whole glow into one white blob.
    float wideScatter = exp(-ang * 24.0) * 0.04;
    float corona = exp(-ang * 380.0) * 0.35;
    float sunCore = exp(-ang * 2800.0) * 4.5;
    c += vec3(1.0, 0.82, 0.54) * wideScatter * sunFactor * haze;
    c += vec3(1.0, 0.88, 0.68) * corona * sunFactor * haze;
    if (withDisk && uDayFactor > 0.2) {
      float occlude = 1.0 - cloudMask * mix(0.35, 0.95, uRainFactor);
      c += vec3(1.0, 0.96, 0.88) * sunCore * sunFactor * occlude * haze;
    }
  }
  return c;
}

float fresnelDielectric(float cosI, float eta) {
  float sin2T = eta * eta * (1.0 - cosI * cosI);
  float cosT = sqrt(max(0.0, 1.0 - sin2T));
  float rs = (eta * cosI - cosT) / (eta * cosI + cosT);
  float rp = (cosI - eta * cosT) / (cosI + eta * cosT);
  return 0.5 * (rs * rs + rp * rp);
}

vec3 waterAttenuation(vec3 p, vec3 lightDir) {
  if (uWaterOn > 0.5 && p.y < uWaterY) {
    float depth = min(max(uWaterY - p.y, 0.0), 12.0);
    return exp(-uWaterAbsorb * depth / max(lightDir.y, 0.35));
  }
  return vec3(1.0);
}

vec3 clampRadiance(vec3 r) {
  if (r.x != r.x || abs(r.x) > 1e10) r.x = 0.0;
  if (r.y != r.y || abs(r.y) > 1e10) r.y = 0.0;
  if (r.z != r.z || abs(r.z) > 1e10) r.z = 0.0;
  r = max(r, vec3(0.0));
  float luma = dot(r, vec3(0.2126, 0.7152, 0.0722));
  float limit = max(uSampleClamp, 0.05);
  if (luma > limit) r *= limit / luma;
  return min(r, vec3(limit * 3.0));
}
`;

export const RAY_FRAGMENT =
  SCENE +
  /* glsl */ `
out vec4 fragColor;

vec3 fixedHemisphere(vec3 n, int index, int count) {
  vec3 t, b;
  orthonormalBasis(n, t, b);
  float fi = float(index);
  float r = sqrt((fi + 0.5) / float(count));
  float phi = fi * 2.39996323;
  return normalize(t * (r * cos(phi)) + b * (r * sin(phi)) + n * sqrt(max(0.0, 1.0 - r * r)));
}

vec3 rayDirect(vec3 p, vec3 n, vec3 albedo, out float sunVis) {
  vec3 radiance = vec3(0.0);
  sunVis = 1.0;
  float sunNd = max(dot(n, uLightDir), 0.0);
  if (dot(uLightColor, vec3(1.0)) > 0.0) {
    float visible = softShadow(p, n, uLightDir, sunSoftness(), 80.0);
    // A deck passing overhead takes most of the sun out of the whole patch it covers.
    // It rides on sunVis rather than on the direct term alone, so the sky ambient below
    // dims with it: a surface under cloud sees less of the sun *and* less of the sky,
    // which is the difference between weather and a shadow.
    visible *= cloudShadowFactor(p, uLightDir);
    sunVis = visible;
    if (sunNd > 0.0) {
      radiance += uLightColor * (sunNd / PI) * albedo * visible * waterAttenuation(p, uLightDir) * 1.35;
    }
    // Under the surface the waves focus the same sunlight onto the floor as a
    // moving net. Kept faint: a strong net floods the whole column and the water
    // reads as milk instead of as water.
    float caustics =
        (uWaterOn > 0.5 && p.y < uWaterY) ? waterCaustics(p.xz) * 0.18 * visible : 0.0;
    radiance += uLightColor * caustics;
  }
  if (dot(uTorchColor, vec3(1.0)) > 0.0) {
    for (int k = 0; k < TORCH_COUNT; k++) {
      vec3 lp = uTorchPos[k] - p;
      float d2 = max(dot(lp, lp), 1e-4);
      vec3 ld = lp * inversesqrt(d2);
      float ndl = max(dot(n, ld), 0.0);
      if (ndl <= 0.0) continue;
      float visible = softShadow(p, n, ld, 0.2, sqrt(d2) - 0.2);
      radiance += uTorchColor * (ndl / (d2 + 1.0)) * (5.0 / PI) * albedo * visible;
    }
  }
  return radiance;
}

vec3 secondaryRadiance(vec3 ro, vec3 rd, bool withSunDisk);

vec3 rayIndirect(vec3 p, vec3 n, vec3 albedo, float sunVis) {
  // No distance-field ambient occlusion here: on a flat plane the interpolated
  // clearance reads as scattered spots, and the shadow shape is already carried
  // by the cone-traced sun visibility below.
  // Sky occlusion: a point the sun cannot reach also sees less of the sky, so
  // the ambient falls off inside a shadow instead of filling it in.
  float skyOcc = mix(0.16, 1.0, sunVis);
  vec3 bounce = (uSkyHorizon + uSkyZenith) * 0.28 * skyOcc;

  // One indirect bounce per sample: a cosine-ish direction over the hemisphere.
  // The directions are fixed, so neighbouring pixels get the same estimate and
  // the image stays free of per-pixel noise.
  int count = clamp(uMaxBounces, 0, 6);
  vec3 indirect = vec3(0.0);
  for (int i = 0; i < 6; i++) {
    if (i >= count) break;
    vec3 rd = fixedHemisphere(n, i, count);
    vec3 rad = secondaryRadiance(p + n * SHADOW_EPSILON, rd, false);
    indirect += rad * albedo * 0.5;
  }
  if (count > 0) indirect /= float(count);
  indirect *= mix(0.22, 0.45, sunVis);
  return albedo * bounce + indirect;
}

vec3 secondaryRadiance(vec3 ro, vec3 rd, bool withSunDisk) {
  Hit hit = intersectScene(ro, rd);
  if (hit.kind == 0) return skyRadiance(rd, withSunDisk, true);
  if (hit.kind == 3) return hit.emission;
  if (hit.kind == 2) return uWaterAmbient;
  vec3 p = ro + rd * hit.t;
  vec3 n = hit.normal;
  vec3 albedo = hit.albedo;
  vec3 bounce = (uSkyHorizon + uSkyZenith) * 0.22;
  vec3 c = albedo * bounce;
  float ndl = max(dot(n, uLightDir), 0.0);
  float vis = ndl > 0.0 ? softShadow(p, n, uLightDir, sunSoftness(), 80.0) : 0.0;
  if (vis > 0.0) {
    c += albedo * uLightColor * (ndl / PI) * vis * waterAttenuation(p, uLightDir);
    float caustics = (uWaterOn > 0.5 && p.y < uWaterY) ? waterCaustics(p.xz) * 0.18 * vis : 0.0;
    c += uLightColor * caustics;
  }
  return c;
}

// The surface splits what the eye sees: part of it reflects off the waves, part
// refracts into the water and keeps going until it meets the floor. Marching
// that second leg through the voxel grid is what makes the lake read as
// transparent, and the caustics arrive with it because the floor is shaded by
// the same sun.
vec3 rayWater(vec3 p, vec3 normal, vec3 rd) {
  bool fromAbove = rd.y < 0.0;
  vec3 wn = normalize(normal);
  vec3 n = fromAbove ? wn : -wn;
  float eta = fromAbove ? 1.0 / 1.333 : 1.333;
  float cosI = abs(dot(rd, n));
  float fresnel = fresnelDielectric(cosI, eta);
  // A shallow reflectance floor is what kept the surface opaque: anything above
  // ~0.22 mixes so much sky into the view that the water reads as milk.
  float reflectance = clamp(0.02 + 0.55 * fresnel, 0.0, 0.65);

  // One cloud shade for the whole column: the surface and its floor are a few blocks
  // apart, and a deck 90 blocks up covers both the same way.
  float cloudShade = cloudShadowFactor(p, uLightDir);
  vec3 reflected = secondaryRadiance(p + n * SHADOW_EPSILON, reflect(rd, n), false);

  // refract() returns a zero vector past the critical angle, so mirror there
  // instead of marching a degenerate ray.
  vec3 refracted = refract(rd, n, eta);
  if (dot(refracted, refracted) < 1e-8) refracted = reflect(rd, n);

  // Only the leg that stays inside the water loses light to absorption. Seen
  // from below, the transmitted ray leaves the lake, so its path is air.
  float waterPath = fromAbove ? 1.0 : 0.0;
  vec3 deep = uWaterAmbient * vec3(0.35, 0.65, 0.85);
  vec3 through = deep;
  float hitT; ivec3 cell; vec3 bn; vec3 ba;
  vec3 entry = p - n * SHADOW_EPSILON;
  if (dda(entry - uGridOrigin, refracted, 60.0, hitT, cell, bn, ba)) {
    vec3 bp = entry + refracted * hitT;
    float ndl = max(dot(bn, uLightDir), 0.0);
    float vis = ndl > 0.0 ? softShadow(bp, bn, uLightDir, sunSoftness(), 80.0) * cloudShade : 0.0;
    vec3 bottomCol = ba * (uSkyHorizon + uSkyZenith) * 0.5 * 0.6;
    if (vis > 0.0) {
      bottomCol += ba * uLightColor * (ndl / PI) * vis;
      if (uWaterOn > 0.5 && bp.y < uWaterY) {
        bottomCol += uLightColor * waterCaustics(bp.xz) * 0.18 * vis;
      }
    }
    // The column dims and tints the floor by itself. No ambient fill is added on
    // top: that flat term was the milky cast.
    through = bottomCol * vec3(0.45, 0.78, 0.88) * exp(-uWaterAbsorb * 1.2 * hitT * waterPath);
  }

  vec3 col = reflected * reflectance + through * (1.0 - reflectance);

  if (fromAbove) {
    vec3 hv = normalize(uLightDir - rd);
    float glint = pow(max(dot(n, hv), 0.0), 90.0);
    if (glint > 1e-4) {
      float vis = softShadow(p, n, uLightDir, sunSoftness(), 80.0) * cloudShade;
      col += uLightColor * glint * vis;
    }
  }
  return col;
}

void main() {
  vec3 dir = rayDirection(gl_FragCoord.xy);

  bool submerged = uWaterOn > 0.5 && uCamPos.y < uWaterY;
  Hit hit = intersectScene(uCamPos, dir);
  float primaryT = hit.kind == 0 ? 1e9 : hit.t;

  vec3 radiance;
  if (hit.kind == 0) {
    radiance = submerged ? uWaterAmbient : skyRadiance(dir, true, false);
  } else if (hit.kind == 3) {
    radiance = hit.emission;
  } else if (hit.kind == 2) {
    radiance = rayWater(uCamPos + dir * primaryT, hit.normal, dir);
  } else {
    vec3 p = uCamPos + dir * primaryT;
    float sunVis = 1.0;
    // Rain darkens every material and lays a thin film of water on the faces that look
    // up at the sky, which is what makes wet grass, stone and wood read as wet instead
    // of merely dim: the film mirrors the sky with a dielectric Fresnel curve, so it
    // only appears where the view grazes the surface.
    vec3 albedo = hit.albedo * mix(1.0, 0.68, uRainFactor);
    radiance = rayDirect(p, hit.normal, albedo, sunVis) + rayIndirect(p, hit.normal, albedo, sunVis);
    if (uRainFactor > 0.01 && hit.normal.y > 0.5) {
      vec3 reflDir = reflect(dir, hit.normal);
      float cosI = max(reflDir.y, 1e-4);
      float wet = clamp(fresnelDielectric(cosI, 1.33) * uRainFactor * 1.6, 0.0, 0.55);
      radiance = mix(radiance, skyRadiance(reflDir, false, true), wet);
    }
  }

  if (submerged) {
    float dist = min(primaryT, 16.0);
    vec3 att = exp(-uWaterAbsorb * dist);
    radiance = radiance * att + uWaterAmbient * (1.0 - att) * 0.5;
  }

  // Haze goes on every surface the primary ray found -- terrain and the lake alike --
  // but not while the camera is under water, where the absorption above already is the
  // haze. The sky keeps its own distance term inside skyRadiance.
  if (hit.kind != 0 && !submerged) {
    radiance = applyAtmosphericFog(radiance, min(primaryT, DEPTH_RANGE), dir);
  }

  float depthCode = primaryT < 1.0e8 ? min(primaryT, DEPTH_RANGE) / DEPTH_RANGE : 1.0;
  // The clamp is a firefly guard for surfaces, where an indirect hit on the sun can
  // throw one pixel far above its neighbours. The sky is not a firefly: clamping it
  // rescales the whole sun down to the clamp value, which is a flat plateau with a
  // hard knee where the plateau ends. The ray buffer is float, so an unclamped sky
  // reaches the display pass as real HDR and the tone curve rolls it off smoothly
  // instead of drawing a white disc with an outline.
  vec3 finalRad = hit.kind == 0 ? min(max(radiance, vec3(0.0)), vec3(16.0)) : clampRadiance(radiance);
  fragColor = vec4(finalRad, depthCode);
}
`;

export const GBUF_FRAGMENT =
  COMMON +
  /* glsl */ `
uniform float uWaterOn;
uniform float uWaterY;
uniform vec3 uTorchPos[5];

const float DEPTH_MAX = 110.0;

out vec4 fragColor;

void main() {
  vec3 dir = rayDirection(gl_FragCoord.xy);
  vec3 rd = safeDirection(dir);
  vec3 gridRo = uCamPos - uGridOrigin;

  vec3 n;
  float depth;
  float isWater = 0.0;

  float voxelT; ivec3 cell; vec3 voxelNormal; vec3 voxelAlbedo;
  bool hasVoxel = dda(gridRo, rd, 1e9, voxelT, cell, voxelNormal, voxelAlbedo);
  n = hasVoxel ? voxelNormal : vec3(0.0);
  depth = hasVoxel ? voxelT : 1e9;

  if (uWaterOn > 0.5 && abs(rd.y) > 1e-6) {
    float waterT = (uWaterY - uCamPos.y) / rd.y;
    if (waterT > 1e-4 && waterT < depth) {
      vec3 p = uCamPos + rd * waterT;
      if (abs(p.x - uWaterCenter.x) < WATER_HALF_EXTENT && abs(p.z - uWaterCenter.y) < WATER_HALF_EXTENT) {
        n = waterNormal(vec2(p.x, p.z), rd.y > 0.0 ? -1.0 : 1.0);
        depth = waterT;
        isWater = 1.0;
      }
    }
  }

  if (depth > 1e8) {
    fragColor = vec4(0.5, 0.5, 1.0, 0.0);
    return;
  }

  float depthNorm = clamp(depth / DEPTH_MAX, 0.0, 1.0);
  fragColor = vec4(n.x * 0.5 + 0.5, n.y * 0.5 + 0.5, depthNorm, isWater);
}
`;

export const DISPLAY_FRAGMENT = /* glsl */ `
precision highp float;
uniform sampler2D uAccum;
uniform sampler2D uGBuffer;
uniform vec2 uAccumSize;
uniform float uExposure;
uniform float uDenoise;
in vec2 vUv;
out vec4 fragColor;

vec3 fetchAccum(ivec2 p) {
  ivec2 maxP = ivec2(uAccumSize) - 1;
  return max(texelFetch(uAccum, clamp(p, ivec2(0), maxP), 0).rgb, vec3(0.0));
}

vec3 gbuf(ivec2 p) {
  ivec2 size = textureSize(uGBuffer, 0);
  return texelFetch(uGBuffer, clamp(p, ivec2(0), size - ivec2(1)), 0).rgb;
}

float gbufWater(ivec2 p) {
  ivec2 size = textureSize(uGBuffer, 0);
  return texelFetch(uGBuffer, clamp(p, ivec2(0), size - ivec2(1)), 0).a;
}

vec3 acesFilm(vec3 x) {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

float luma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

vec3 decodeNormal(vec3 g) { vec2 p = g.xy * 2.0 - 1.0; float nz = sqrt(max(0.0, 1.0 - dot(p, p))); return normalize(vec3(p, nz)); }

vec3 resample() {
  vec2 coord = vUv * uAccumSize - 0.5;
  ivec2 base = ivec2(floor(coord));
  vec2 f = coord - vec2(base);
  return mix(
    mix(fetchAccum(base), fetchAccum(base + ivec2(1, 0)), f.x),
    mix(fetchAccum(base + ivec2(0, 1)), fetchAccum(base + ivec2(1, 1)), f.x),
    f.y
  );
}

// Cross-bilateral filter: neighbours only contribute when their guide-buffer
// normal and depth match the centre, so the smoothing never bleeds across
// silhouettes or into the sky.
vec3 denoisePass(ivec2 p) {
  vec3 center = fetchAccum(p);
  vec3 g0 = gbuf(p);
  float d0 = g0.z;
  vec3 n0 = decodeNormal(g0);
  float l0 = luma(center);
  vec3 sum = vec3(0.0);
  float wsum = 0.0;
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      ivec2 q = p + ivec2(x, y);
      vec3 g = gbuf(q);
      float wn = pow(max(dot(decodeNormal(g), n0), 0.0), 24.0);
      float wd = exp(-abs(g.z - d0) * 120.0);
      float wc = exp(-abs(luma(fetchAccum(q)) - l0) * 18.0);
      float w = wn * wd * wc;
      if (x == 0 && y == 0) w = max(w, 1e-3);
      sum += fetchAccum(q) * w;
      wsum += w;
    }
  }
  return sum / max(wsum, 1e-4);
}

void main() {
  vec3 c;
  ivec2 p = ivec2(floor(vUv * uAccumSize));
  if (uDenoise < 0.5) {
    c = resample();
  } else {
    c = denoisePass(p);
  }

  if (c.r != c.r || c.g != c.g || c.b != c.b || !(abs(c.r) < 1e8) || !(abs(c.g) < 1e8) || !(abs(c.b) < 1e8)) c = vec3(0.0);
  c = min(max(c, vec3(0.0)), vec3(16.0));
  c = acesFilm(c * uExposure * 0.78);
  fragColor = vec4(pow(c, vec3(1.0 / 2.2)), 1.0);
}
`;

export const POST_FRAGMENT = /* glsl */ `
precision highp float;
uniform sampler2D uPT;
uniform vec2 uResolution;
uniform vec2 uSunScreen;
uniform float uSunVisible;
uniform float uTime;
uniform float uBloom;
uniform float uBloomIntensity;
uniform float uGodrays;
uniform float uFlare;
uniform float uRayLod;
in vec2 vUv;
out vec4 fragColor;

float luma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

vec3 sampleSource(vec2 uv) {
  return texture(uPT, uv).rgb;
}

vec3 brightPass(vec2 uv) {
  vec3 c = sampleSource(uv);
  float b = smoothstep(0.95, 1.15, luma(c));
  return c * b;
}

// The shaft source is the frame itself: only pixels bright enough to be open sky
// feed the march, so terrain and canopy that sit in front of the sun occlude the
// beam and the shafts stretch out long between the leaves.
vec3 rayBright(vec2 uv) {
  vec3 c = sampleSource(uv);
  float skyMask = smoothstep(0.45, 0.72, luma(c));
  float distToSun = length(uv - uSunScreen);
  // A rational decay instead of a Gaussian: 1 / (1 + k d^2) has no knee and no radius
  // where the curve "runs out", so the shafts fade continuously all the way down to
  // the canopy instead of terminating on a circle at some screen distance.
  float sunWeight = 1.0 / (1.0 + distToSun * distToSun * 18.0);
  return vec3(1.0, 0.88, 0.65) * skyMask * sunWeight;
}

void main() {
  float aspect = uResolution.x / max(uResolution.y, 1.0);
  vec3 base = sampleSource(vUv);

  vec3 bloom = vec3(0.0);
  if (uBloom > 0.5) {
    float bw = 0.0;
    for (int i = 0; i < 24; i++) {
      float fi = float(i);
      float ang = fi * 2.39996323;
      float r = sqrt((fi + 0.5) / 24.0) * 0.012;
      vec2 uv = vUv + vec2(cos(ang) * r / aspect, sin(ang) * r);
      if (uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0) { bloom += brightPass(uv); bw += 1.0; }
    }
    bloom /= max(bw, 1.0);
  }

  vec3 rays = vec3(0.0);
  if (uGodrays > 0.5 && uSunVisible > 0.5) {
    vec2 delta = (uSunScreen - vUv) / 100.0;
    float jitter = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
    vec2 uv = vUv + delta * jitter;
    float illum = 1.0;
    for (int i = 0; i < 100; i++) {
      uv += delta;
      if (uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0) {
        vec3 a = rayBright(uv);
        rays += a * illum;
      }
      illum *= 0.976;
    }
    rays /= 100.0;
  }

  vec3 flare = vec3(0.0);
  if (uFlare > 0.5 && uSunVisible > 0.5) {
    vec2 axis = vec2(0.5) - uSunScreen;
    for (int i = 0; i < 5; i++) {
      float k = -0.3 + float(i) * 0.5;
      vec2 gp = uSunScreen + axis * (1.0 + k);
      float d = length(vUv - gp);
      float size = 0.02 + 0.015 * float(i);
      int m = i - (i / 3) * 3;
      vec3 col = m == 0 ? vec3(1.0, 0.55, 0.3) : (m == 1 ? vec3(0.4, 0.6, 1.0) : vec3(0.7, 0.95, 0.6));
      flare += col * (1.0 - smoothstep(0.0, size, d)) * (0.18 / (1.0 + float(i)));
    }
    flare *= uSunVisible;
  }

  vec3 col = base;
  col += bloom * uBloomIntensity * uBloom;

  // Shafts only show where the pixel underneath is dark — canopy, trunk, shaded
  // ground. A gate that ramps *up* with the base luma does the opposite: its centre
  // value is the lowest on screen, so the product of gate and falloff peaks on an
  // annulus and draws a bright circle with a hollow middle.
  float isSurface = 1.0 - smoothstep(0.22, 0.48, luma(base));
  col += rays * (isSurface * 2.4 + 0.06) * uGodrays;

  col += flare * uFlare;

  col = col / (1.0 + max(vec3(0.0), col - 0.95) * 0.5);
  // ANGLE has no isfinite, and one bad pixel of the tonemapped frame would otherwise spread
  // through the flare sum and leave the canvas showing the page background instead.
  if (col.x != col.x || col.y != col.y || col.z != col.z ||
      !(abs(col.x) < 1e6) || !(abs(col.y) < 1e6) || !(abs(col.z) < 1e6)) col = vec3(0.0);
  col = clamp(col, vec3(0.0), vec3(1.0));
  fragColor = vec4(col, 1.0);
}
`;

// ---------------------------------------------------------------------------
// Physical rain: 3,000 instanced streaks drawn into the finished frame.
//
// The drops exist in the world rather than on the screen. They occupy a disc that
// follows the camera, they fall under gravity and lean with the same wind factor that
// moves the canopy and both cloud decks, each one is stopped by the top of the column it
// is over, and each one is hidden by whatever the ray pass put in front of it. The old
// pass drew straight lines into the post shader over the whole image, so rain painted
// itself across a wall a metre from the camera and never touched the ground.
//
// Nothing here is random per frame: every drop is a hash of its instance index, and its
// position is that hash advanced by uTime. Two frames of the same second therefore show
// the same curtain at the same height, exactly like the rest of the renderer.
// ---------------------------------------------------------------------------
export const RAIN_VERTEX = /* glsl */ `
precision highp float;
precision highp int;
in vec2 corner;
in vec2 aSeed;
uniform float uTime;
uniform float uRainFactor;
uniform float uWindFactor;
uniform float uRainRadius;
uniform float uRainHeight;
uniform float uFallSpeed;
uniform vec3 uGridOrigin;
uniform vec2 uWaterCenter;
uniform float uWaterOn;
uniform float uWaterY;
uniform vec2 uResolution;
uniform sampler2D uGBuffer;
uniform sampler2D uSurface;
out vec2 vQuad;
out float vAlpha;

const ivec2 GRID_XZ = ivec2(${VOXEL_GRID.x}, ${VOXEL_GRID.z});
const float WATER_HALF_EXTENT = 36.0;
// The guide buffer stores depth divided by this, in units of 1/255 of a byte.
const float GUIDE_DEPTH = 110.0;
// The wind blows along the same heading the cloud drift uses, so the streaks, the decks
// and the sway of the leaves all lean the same way.
const vec2 WIND_DIR = vec2(0.923, 0.388);

vec2 hash22Rain(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.xx + p3.yz) * p3.zy);
}

void main() {
  vQuad = corner;
  vAlpha = 0.0;

  vec2 rnd = hash22Rain(aSeed);
  vec2 rnd2 = hash22Rain(aSeed + vec2(37.13, 11.77));

  // A disc, so the field has no corners to fade out, and centred on the camera because
  // the curtain is weather around the viewer rather than a fixed volume to walk through.
  float ang = rnd.x * 6.28318530718;
  float rr = sqrt(rnd.y) * uRainRadius;
  vec3 world = cameraPosition;
  world.x += cos(ang) * rr;
  world.z += sin(ang) * rr;

  // The cycle runs from uRainHeight above the eye to the same distance below it, so a
  // drop is always visible somewhere in the frame the player is actually looking at.
  float span = 2.0 * uRainHeight;
  float speed = uFallSpeed * mix(0.72, 1.18, rnd2.x);
  float fall = mod(rnd2.y * span + uTime * speed, span);
  world.y = cameraPosition.y + uRainHeight - fall;

  float slant = 0.35 * uWindFactor;
  vec3 vel = normalize(vec3(WIND_DIR.x * slant, -1.0, WIND_DIR.y * slant));
  float dropLen = mix(0.5, 1.3, rnd2.x) * (1.0 + 0.35 * uWindFactor);

  vec3 viewPos = (viewMatrix * vec4(world, 1.0)).xyz;
  vec3 tailPos = (viewMatrix * vec4(world - vel * dropLen, 1.0)).xyz;
  vec3 axis = tailPos - viewPos;
  float axisLen = max(length(axis), 1e-4);
  vec3 dirV = axis / axisLen;
  vec3 side = normalize(vec3(-dirV.y, dirV.x, 0.0));
  float halfWidth = 0.012 + 0.016 * fract(rnd.x * 7.13);
  // A streak thinner than a pixel does not vanish, it flickers as it crosses the grid:
  // the quad is widened to whatever it takes to cover most of a pixel, which is what lets
  // a drop 25 blocks away still read as rain instead of as sparkly noise.
  float pxPerWorld = projectionMatrix[1][1] * max(uResolution.y, 1.0) * 0.5 / max(-viewPos.z, 0.1);
  halfWidth = max(halfWidth, 0.6 / max(pxPerWorld, 1e-4));
  vec3 posV = mix(viewPos, tailPos, 0.5)
    + dirV * (corner.y * axisLen * 0.5)
    + side * (corner.x * halfWidth);

  gl_Position = projectionMatrix * vec4(posV, 1.0);
  vec2 screen = gl_Position.xy / max(gl_Position.w, 1e-4) * 0.5 + 0.5;

  // Collision with the world: uSurface holds, for every column of the voxel window, the
  // height of its top face. A drop below it is gone -- it landed -- so rain stops on
  // grass, on a canopy and on the lake rather than falling through into a cave.
  ivec2 cell = ivec2(floor(world.xz - uGridOrigin.xz));
  float alpha = uRainFactor;
  if (cell.x < 0 || cell.y < 0 || cell.x >= GRID_XZ.x || cell.y >= GRID_XZ.y) {
    alpha = 0.0;
  } else {
    float surface = float(texelFetch(uSurface, cell, 0).r) * 255.0 + uGridOrigin.y;
    bool onLake = uWaterOn > 0.5
      && abs(world.x - uWaterCenter.x) < WATER_HALF_EXTENT
      && abs(world.z - uWaterCenter.y) < WATER_HALF_EXTENT;
    if (onLake) surface = max(surface, uWaterY);
    if (world.y < surface) alpha = 0.0;
  }

  // Occlusion, done by hand: every offscreen target is created without a depth
  // attachment, so there is no depth buffer to test against. The guide buffer stores the
  // surface distance of the pixel the ray pass hit, in the same linear units, and a drop
  // farther away than that is behind geometry.
  // textureLod rather than texture(): an implicit level needs screen-space derivatives,
  // which a vertex shader does not have, and the guide buffer is a nearest-sampled byte
  // target whose only correct level is 0.
  float guide = textureLod(uGBuffer, screen, 0.0).z;
  if (guide < 0.999 && -viewPos.z > guide * GUIDE_DEPTH) alpha = 0.0;

  alpha *= 1.0 - smoothstep(uRainRadius * 0.55, uRainRadius, length(world.xz - cameraPosition.xz));

  if (alpha <= 0.001) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }
  vAlpha = alpha;
}
`;

export const RAIN_FRAGMENT = /* glsl */ `
precision highp float;
in vec2 vQuad;
in float vAlpha;
out vec4 fragColor;

void main() {
  // Brightest along the middle of the streak and at its head, faded into the tail, so a
  // drop reads as a falling glint rather than as a drawn line.
  float core = pow(max(1.0 - abs(vQuad.x), 0.0), 1.6);
  float along = smoothstep(-1.0, -0.4, vQuad.y) * (0.35 + 0.65 * smoothstep(1.0, 0.2, vQuad.y));
  float a = core * along * vAlpha;
  if (a <= 0.002) discard;
  fragColor = vec4(vec3(0.62, 0.72, 0.85), a);
}
`;
