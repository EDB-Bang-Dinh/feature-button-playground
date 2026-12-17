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

const ivec3 GRID = ivec3(${VOXEL_GRID.x}, ${VOXEL_GRID.y}, ${VOXEL_GRID.z});
const float PI = 3.14159265358979;
const float TORCH_FLAME_RADIUS = 0.34;
const float WATER_HALF_EXTENT = 36.0;
const float SHADOW_EPSILON = 0.005;
const float CLOUD_HEIGHT = 90.0;
const float CLOUD_SCALE = 0.0045;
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

float fbm2(vec2 p) {
  float v = 0.0;
  float a = 0.5;
  for (int i = 0; i < 5; i++) {
    v += a * noise2(p);
    p = p * 2.03 + vec2(11.3, 7.7);
    a *= 0.5;
  }
  return v;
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

vec3 rayDirection(vec2 jitteredPixel) {
  vec2 ndc = (jitteredPixel / uRenderSize) * 2.0 - 1.0;
  return normalize(uCamForward + ndc.x * uTanHalfFov * uAspect * uCamRight + ndc.y * uTanHalfFov * uCamUp);
}

vec3 waterNormal(vec2 xz, float signY) {
  float p1 = dot(xz, vec2(0.55, 0.35)) + uTime * 0.9;
  float p2 = dot(xz, vec2(-0.32, 0.68)) - uTime * 1.3;
  float p3 = dot(xz, vec2(1.15, -0.85)) + uTime * 2.1;
  float p4 = dot(xz, vec2(2.3, 1.7)) + uTime * 3.0;
  float dhx = (0.33 * cos(p1) - 0.128 * cos(p2) + 0.288 * cos(p3) + 0.276 * cos(p4)) * uWaveAmp;
  float dhz = (0.21 * cos(p1) + 0.272 * cos(p2) - 0.213 * cos(p3) + 0.204 * cos(p4)) * uWaveAmp;
  return signY * normalize(vec3(-dhx, 1.0, -dhz));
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
      hitT = tEnter;
      hitCell = cell;
      hitAlbedo = first.rgb;
      return true;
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
// Distance to the first solid voxel along a straight line, or -1.0 when nothing
// blocks the path. The offsets are in world space and the traversal works in grid
// space, so the origin is shifted here once for every caller.
// The start point has to clear the surface's own voxel: dda tests the cell it enters,
// so a ray that begins inside that voxel reports a hit at t = 0 and the point shades
// as fully blocked. The bias along the light direction stays small, because every unit
// of it lifts the whole shadow off the surface it belongs to and opens a bright seam
// where a wall meets the ground.
float traceVoxelShadowRay(vec3 worldOrigin, vec3 worldNormal, vec3 rayDir, float maxDistance) {
  vec3 gridOrigin = worldOrigin - uGridOrigin;
  ivec3 selfCell = ivec3(floor(worldOrigin - worldNormal * 0.05 - uGridOrigin));
  vec3 ro = gridOrigin + worldNormal * 0.045 + rayDir * 0.004;
  float maxT = maxDistance;
  float traveled = 0.0;
  for (int attempt = 0; attempt < 3; attempt++) {
    float hitT; ivec3 cell; vec3 hitN; vec3 hitAlb;
    if (!dda(ro, rayDir, maxT, hitT, cell, hitN, hitAlb)) return -1.0;
    if (cell != selfCell) return hitT + traveled;
    float advance = hitT + 1.05;
    ro += rayDir * advance;
    traveled += advance;
    maxT -= advance;
    if (maxT <= 0.0) return -1.0;
  }
  return -1.0;
}

// One centre ray plus four samples spread by the golden angle inside the sun's
// angular disc. The five directions are fixed, so nothing reads the interpolated
// distance field and no per-pixel hash jitters them: the shadow shape is the real
// voxel silhouette and a flat surface cannot pick up spots. A blocker far from the
// shaded point lifts the darkest value, which is what widens the penumbra.
float softShadow(vec3 origin, vec3 normal, vec3 dir, float coneAngle, float maxDistance) {
  vec3 tAxis, bAxis;
  orthonormalBasis(dir, tAxis, bAxis);
  float radius = clamp(coneAngle, 0.005, 0.06);

  float lit = 0.0;
  float blockDist = 0.0;
  float blockers = 0.0;

  for (int i = 0; i < 5; i++) {
    vec3 sampleDir = dir;
    if (i > 0) {
      float fi = float(i);
      float r = sqrt(fi / 5.0) * radius;
      float theta = fi * 2.39996323;
      sampleDir = normalize(dir + (tAxis * cos(theta) + bAxis * sin(theta)) * r);
    }
    float hit = traceVoxelShadowRay(origin, normal, sampleDir, maxDistance);
    if (hit < 0.0) {
      lit += 1.0;
    } else {
      blockDist += hit;
      blockers += 1.0;
    }
  }

  float visibility = lit / 5.0;
  float avgDist = blockers > 0.0 ? blockDist / blockers : 0.0;
  float distSoften = clamp(avgDist / 18.0, 0.0, 1.0) * 0.25;
  return mix(distSoften, 1.0, visibility);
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

vec3 skyRadiance(vec3 d, bool withDisk) {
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
  if (d.y > 0.02) {
    float t = (CLOUD_HEIGHT - uCamPos.y) / d.y;
    vec2 baseUv =
      (uCamPos.xz + d.xz * t) * (CLOUD_SCALE * 1.4) + vec2(uTime * 0.012, uTime * 0.005);
    float n1 = fbm2(baseUv);
    float n2 = fbm2(baseUv + sunAz.xz * 0.05 + vec2(0.025));
    float density = smoothstep(0.46, 0.74, n1);
    if (density > 0.001) {
      float thickness = clamp((n1 - n2) * 6.5 + 0.35, 0.0, 1.0);
      vec3 cloudDark = mix(vec3(0.2, 0.24, 0.35), vec3(0.38, 0.45, 0.6), uDayFactor);
      vec3 cloudBright = mix(vec3(0.55, 0.45, 0.55), vec3(1.05, 1.02, 0.96), uDayFactor);
      vec3 cloudCol = mix(cloudDark, cloudBright, thickness);
      float horizonFade = smoothstep(0.02, 0.15, d.y);
      cloudMask = density * horizonFade * 0.88;
      c = mix(c, cloudCol, cloudMask);
    }
  }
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
  if (uDayFactor > 0.04) {
    float ang = max(1.0 - sd, 0.0);
    // The sky is no longer clamped in the ray pass, so these values reach the tone
    // curve as real HDR and roll off on their own. Keep the wide haze small, because
    // a broad term is what turned the whole glow into one white blob.
    float wideScatter = exp(-ang * 24.0) * 0.04;
    float corona = exp(-ang * 380.0) * 0.35;
    float sunCore = exp(-ang * 2800.0) * 4.5;
    c += vec3(1.0, 0.82, 0.54) * wideScatter * sunFactor;
    c += vec3(1.0, 0.88, 0.68) * corona * sunFactor;
    if (withDisk && uDayFactor > 0.2) {
      c += vec3(1.0, 0.96, 0.88) * sunCore * sunFactor * (1.0 - cloudMask * 0.35);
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
  if (hit.kind == 0) return skyRadiance(rd, withSunDisk);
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
    float vis = ndl > 0.0 ? softShadow(bp, bn, uLightDir, sunSoftness(), 80.0) : 0.0;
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
      float vis = softShadow(p, n, uLightDir, sunSoftness(), 80.0);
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
    radiance = submerged ? uWaterAmbient : skyRadiance(dir, true);
  } else if (hit.kind == 3) {
    radiance = hit.emission;
  } else if (hit.kind == 2) {
    radiance = rayWater(uCamPos + dir * primaryT, hit.normal, dir);
  } else {
    vec3 p = uCamPos + dir * primaryT;
    float sunVis = 1.0;
    radiance = rayDirect(p, hit.normal, hit.albedo, sunVis) + rayIndirect(p, hit.normal, hit.albedo, sunVis);
  }

  if (submerged) {
    float dist = min(primaryT, 16.0);
    vec3 att = exp(-uWaterAbsorb * dist);
    radiance = radiance * att + uWaterAmbient * (1.0 - att) * 0.5;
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
  col = clamp(col, vec3(0.0), vec3(1.0));
  fragColor = vec4(col, 1.0);
}
`;