import { VOXEL_GRID } from "./voxel-volume";

// All tracer passes are GLSL ES 3.00 (THREE.GLSL3) so we can use sampler3D,
// textureSize(), uint bit math and explicit fragment outputs.

export const FULLSCREEN_VERTEX = /* glsl */ `
out vec2 vUv;
void main() {
  vUv = position.xy * 0.5 + 0.5;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}
`;

// Shared helpers compiled into both the trace pass and the guide-buffer pass.
// Every uniform referenced here is also declared per-pass so the two programs
// stay independent; traceUniforms supplies the values for both.
const COMMON = /* glsl */ `
precision highp float;
precision highp int;
uniform highp sampler3D uVolume;
uniform vec3 uGridOrigin;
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
const float SHADOW_EPSILON = 0.002;
const float CLOUD_HEIGHT = 90.0;
const float CLOUD_SCALE = 0.0045;
// Distance range the primary hit distance is encoded into (accumulation alpha).
const float DEPTH_RANGE = 400.0;
const int TORCH_COUNT = 5;

float hash21(vec2 p) {
  vec3 q = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
  q += dot(q, q.yzx + 33.33);
  return fract((q.x + q.y) * q.z);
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

// Analytic water surface: a few travelling sine waves give a perturbed normal so
// the ray-traced lake reflects the sky/sun with shimmer instead of a flat
// mirror. Returns an upward (signY>0) or downward (signY<0) normal at world xz.
vec3 waterNormal(vec2 xz, float signY) {
  float p1 = dot(xz, vec2(0.55, 0.35)) + uTime * 0.9;
  float p2 = dot(xz, vec2(-0.32, 0.68)) - uTime * 1.3;
  float p3 = dot(xz, vec2(1.15, -0.85)) + uTime * 2.1;
  float p4 = dot(xz, vec2(2.3, 1.7)) + uTime * 3.0;
  float dhx = (0.33 * cos(p1) - 0.128 * cos(p2) + 0.288 * cos(p3) + 0.276 * cos(p4)) * uWaveAmp;
  float dhz = (0.21 * cos(p1) + 0.272 * cos(p2) - 0.213 * cos(p3) + 0.204 * cos(p4)) * uWaveAmp;
  return signY * normalize(vec3(-dhx, 1.0, -dhz));
}

// Amanatides-Woo voxel traversal. Origin is in grid space; returns first solid.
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
  ivec3 cell = clamp(ivec3(floor(entry + rd * 1e-4)), ivec3(0), GRID - 1);
  ivec3 stepI = ivec3(sign(rd));
  vec3 stepF = vec3(stepI);
  vec3 boundary = vec3(cell) + max(stepF, vec3(0.0));
  vec3 tNext = (boundary - origin) * invD;
  vec3 tDelta = abs(invD);

  hitNormal = -sign(rd) * vec3(equal(tNear, vec3(tEnter)));
  vec4 first = texelFetch(uVolume, cell, 0);
  if (first.a > 0.5) {
    hitT = tEnter;
    hitCell = cell;
    hitAlbedo = first.rgb;
    return true;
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

// Everything the lighting passes share: the light/water uniforms and the scene
// queries (voxel hit, sky, torch flames). The ray tracer is built on it.
// The guide-buffer pass stays on COMMON, it only needs the camera and the volume.
const SCENE =
  COMMON +
  /* glsl */ `
// Distance field of the same voxel grid: the distance from a point to the
// nearest solid cell. It turns the binary shadow tests into a continuous
// gradient, so the penumbra is smooth instead of stepped.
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
// How deep the light is traced: one indirect ray per step.
uniform int uMaxBounces;
// Luminance clamp for a single frame. It keeps a stray bright firefly from
// blowing out the picture.
uniform float uSampleClamp;

// kind: 0 miss, 1 voxel, 2 water surface, 3 torch flame
struct Hit {
  int kind;
  float t;
  vec3 normal;
  vec3 albedo;
  vec3 emission;
};

// The angular size of the sun drives how wide its penumbra is.
float sunSoftness() {
  return 1.0 / max(tan(uSunRadius), 0.02);
}

// Soft shadow. A handful of binary shadow rays would quantise the penumbra
// into visible steps and, together with the per-pixel offset of the primary
// ray, into grain. Marching the distance field instead gives a continuous
// penumbra: the visibility follows how close the ray passes to the geometry.
// softness is the angular size of the light, 1 / tan(angular radius).
float softShadow(vec3 origin, vec3 normal, vec3 dir, float softness, float maxDistance, int steps, float minStep) {
  vec3 ro = origin + normal * 0.02;
  float res = 1.0;
  float t = 0.05;
  for (int i = 0; i < 64; i++) {
    if (i >= steps) break;
    vec3 g = ro + dir * t - uGridOrigin;
    // Outside the voxel grid there is no geometry left to cast a shadow.
    if (any(lessThan(g, vec3(0.0))) || any(greaterThan(g, vec3(GRID)))) break;
    float h = texture(uDist, g / vec3(GRID)).r;
    // The field is signed: a negative value means the ray is inside geometry.
    if (h < 0.0) return 0.0;
    res = min(res, softness * h / t);
    if (res < 0.005) break;
    t += clamp(h * 0.75, minStep, 3.0);
    if (t > maxDistance) break;
  }
  return clamp(res, 0.0, 1.0);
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
      if (abs(p.x) < WATER_HALF_EXTENT && abs(p.z) < WATER_HALF_EXTENT) {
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

// The sky. withDisk adds the sharp sun disk: it belongs to the direct light,
// so the indirect light of the ray tracer has to be sampled without it.
vec3 skyRadiance(vec3 d, bool withDisk) {
  if (d.y < 0.0) return uGroundColor;
  float up = clamp(d.y, 0.0, 1.0);

  // Vertical gradient: warm peach horizon -> pastel lavender zenith.
  vec3 c = mix(uSkyHorizon, uSkyZenith, pow(up, 0.5));

  // Warm sunset band hugging the horizon, brightest toward the sun azimuth.
  vec3 sunAz = normalize(vec3(uLightDir.x, 0.0, uLightDir.z) + vec3(1e-4));
  vec3 dAz = normalize(vec3(d.x, 0.0, d.z) + vec3(1e-4));
  float toSun = max(dot(dAz, sunAz), 0.0);
  float band = pow(1.0 - up, 7.0);
  c += vec3(1.0, 0.5, 0.3) * band * (0.25 + 0.9 * toSun) * uDayFactor;

  // Sun: broad glow plus a crisp disk low in the sky.
  float sd = max(dot(d, uLightDir), 0.0);
  c += uLightColor * (0.25 * pow(sd, 10.0) + 1.5 * pow(sd, 350.0));
  if (withDisk) c += uLightColor * smoothstep(0.99985, 0.99995, sd) * 8.0;

  // Faint twilight stars, fading out as the sun rises.
  float night = 1.0 - uDayFactor;
  if (night > 0.05) {
    vec2 sc = d.xz / max(d.y, 0.08) * 90.0;
    float h = hash21(floor(sc));
    c += vec3(smoothstep(0.986, 1.0, h)) * night * smoothstep(0.1, 0.5, up) * 0.8;
  }

  // Soft volumetric-style cloud deck: sunlit rims over shaded lavender bellies.
  if (d.y > 0.03) {
    float t = (CLOUD_HEIGHT - uCamPos.y) / d.y;
    vec2 cp = (uCamPos.xz + d.xz * t) * CLOUD_SCALE + vec2(uTime * 0.01, uTime * 0.004);
    float cover = smoothstep(0.48, 0.72, fbm2(cp));
    float rim = smoothstep(0.48, 0.72, fbm2(cp + sunAz.xz * 0.12));
    vec3 shade = mix(vec3(0.34, 0.32, 0.46), vec3(0.6, 0.5, 0.6), uDayFactor);
    vec3 lit = vec3(1.0, 0.82, 0.66) * (0.5 + 0.9 * uDayFactor);
    vec3 cloudCol = mix(shade, lit, clamp(rim + 0.3 * toSun, 0.0, 1.0));
    float fade = smoothstep(0.03, 0.16, d.y);
    c = mix(c, cloudCol, cover * fade * 0.92);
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

// Luminance clamp preserves hue: a stray bright sample is scaled down toward
// the threshold instead of being flattened to white. Also sanitises NaN (x != x)
// and negatives, which would otherwise show up as persistent black/white
// speckles (notably over water and underwater).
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

// Deterministic ray tracer.
//
// Nothing here is random: the sun and the torches get their shadows from a
// continuous march of the distance field, and the indirect light a fixed set of
// rays over the hemisphere. One frame is therefore already the final image -
// no grain at all, and the picture while the camera moves is exactly the
// picture at rest.
//
// The trade-off against a path tracer: the colour bleeding of the deep bounces
// (the indirect light carries one bounce of colour) and the multiple mirror
// bounces (only the water reflects).
export const RAY_FRAGMENT =
  SCENE +
  /* glsl */ `
out vec4 fragColor;

// Fixed cosine weighted directions over the hemisphere of a normal.
vec3 fixedHemisphere(vec3 n, int index, int count) {
  vec3 t, b;
  orthonormalBasis(n, t, b);
  float fi = float(index);
  float r = sqrt((fi + 0.5) / float(count));
  float phi = fi * 2.39996323;
  return normalize(t * (r * cos(phi)) + b * (r * sin(phi)) + n * sqrt(max(0.0, 1.0 - r * r)));
}

// Direct light: the sun and every torch are blocked by the distance field, so
// the shadows come out as a smooth gradient instead of a few stepped levels.
vec3 rayDirect(vec3 p, vec3 n, vec3 albedo) {
  vec3 radiance = vec3(0.0);
  float sunNd = max(dot(n, uLightDir), 0.0);
  if (sunNd > 0.0 && dot(uLightColor, vec3(1.0)) > 0.0) {
    float visible = softShadow(p, n, uLightDir, sunSoftness(), 200.0, 48, 0.15);
    radiance += uLightColor * (sunNd / PI) * albedo * visible * waterAttenuation(p, uLightDir);
  }
  if (dot(uTorchColor, vec3(1.0)) > 0.0) {
    for (int k = 0; k < TORCH_COUNT; k++) {
      vec3 lp = uTorchPos[k] - p;
      float d2 = max(dot(lp, lp), 1e-4);
      vec3 ld = lp * inversesqrt(d2);
      float ndl = max(dot(n, ld), 0.0);
      if (ndl <= 0.0) continue;
      // The flame is a small sphere, so its penumbra widens with the distance.
      float visible = softShadow(p, n, ld, sqrt(d2) / TORCH_FLAME_RADIUS, sqrt(d2) - 0.2, 24, 0.4);
      radiance += uTorchColor * (ndl / (d2 + 1.0)) * (5.0 / PI) * albedo * visible;
    }
  }
  return radiance;
}

// Indirect light: a fixed set of rays over the hemisphere. A ray that escapes
// brings the sky (without the sun disk, that one is the direct light), a ray
// that hits a surface brings its colour - one bounce of colour bleeding,
// cheap and without any randomness. The number of rays is the bounce setting:
// more rays give a smoother ambient, fewer make the frame cheaper.
vec3 rayIndirect(vec3 p, vec3 n, vec3 albedo) {
  int count = clamp(uMaxBounces, 2, 12);
  vec3 sum = vec3(0.0);
  vec3 bounce = (uSkyHorizon + uSkyZenith) * 0.5;
  for (int i = 0; i < count; i++) {
    vec3 d = fixedHemisphere(n, i, count);
    Hit h = intersectScene(p + n * SHADOW_EPSILON, d);
    if (h.kind == 0) sum += skyRadiance(d, false);
    else if (h.kind == 3) sum += h.emission;
    else if (h.kind == 2) sum += uWaterAmbient;
    else sum += h.albedo * bounce;
  }
  return albedo * sum / float(count);
}

// Radiance of a secondary ray (the reflection in the water): the sky, the
// flame of a torch or a cheap shading of the surface it hit.
vec3 secondaryRadiance(vec3 ro, vec3 rd) {
  Hit hit = intersectScene(ro, rd);
  if (hit.kind == 0) return skyRadiance(rd, true);
  if (hit.kind == 3) return hit.emission;
  if (hit.kind == 2) return uWaterAmbient;
  vec3 p = ro + rd * hit.t;
  vec3 n = hit.normal;
  vec3 albedo = hit.albedo;
  vec3 bounce = (uSkyHorizon + uSkyZenith) * 0.5;
  vec3 c = albedo * bounce * 0.6;
  float ndl = max(dot(n, uLightDir), 0.0);
  if (ndl > 0.0 && softShadow(p, n, uLightDir, sunSoftness(), 200.0, 48, 0.15) > 0.0) {
    c += albedo * uLightColor * (ndl / PI) * waterAttenuation(p, uLightDir);
  }
  return c;
}

// The water: one mirror ray (the reflection of the sky or of the terrain) and
// the murky tint of the water body behind it.
vec3 rayWater(vec3 p, vec3 normal, vec3 rd) {
  bool fromAbove = rd.y < 0.0;
  vec3 wn = normalize(normal);
  vec3 n = fromAbove ? wn : -wn;
  float eta = fromAbove ? 1.0 / 1.333 : 1.333;
  float cosI = abs(dot(rd, n));
  float fresnel = fresnelDielectric(cosI, eta);
  float reflectance = clamp(0.22 + 0.78 * fresnel, 0.0, 1.0);

  vec3 reflected = secondaryRadiance(p + n * SHADOW_EPSILON, reflect(rd, n));
  vec3 col = reflected * reflectance + uWaterAmbient * (1.0 - reflectance);

  if (fromAbove) {
    // The sun glinting on the ripples.
    vec3 hv = normalize(uLightDir - rd);
    float glint = pow(max(dot(n, hv), 0.0), 90.0);
    if (glint > 1e-4 && softShadow(p, n, uLightDir, sunSoftness(), 200.0, 48, 0.15) > 0.0) {
      col += uLightColor * glint;
    }
  }
  return col;
}

void main() {
  // A fixed sub-pixel offset (the same in every frame) breaks up the aliasing
  // of the voxel edges without turning into noise over time.
  vec2 jitter = vec2(hash21(gl_FragCoord.xy), hash21(gl_FragCoord.xy + 31.7)) - 0.5;
  vec3 dir = rayDirection(gl_FragCoord.xy - 0.5 + jitter);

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
    radiance = rayDirect(p, hit.normal, hit.albedo) + rayIndirect(p, hit.normal, hit.albedo);
  }

  if (submerged) {
    // Underwater: the light is dimmed by the water it travels through.
    float dist = min(primaryT, 16.0);
    vec3 att = exp(-uWaterAbsorb * dist);
    radiance = radiance * att + uWaterAmbient * (1.0 - att) * 0.5;
  }

  float depthCode = primaryT < 1.0e8 ? min(primaryT, DEPTH_RANGE) / DEPTH_RANGE : 1.0;
  fragColor = vec4(clampRadiance(radiance), depthCode);
}
`;

// Single primary ray per pixel: writes surface normal + normalized linear depth
// as the edge guide for the denoiser (a lightweight G-buffer).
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
      if (abs(p.x) < WATER_HALF_EXTENT && abs(p.z) < WATER_HALF_EXTENT) {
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
  // Alpha flags water so the denoiser can average across the rippled surface
  // (wave normals differ every pixel and would otherwise veto the smoothing).
  fragColor = vec4(n.x * 0.5 + 0.5, n.y * 0.5 + 0.5, depthNorm, isWater);
}
`;

// Final composite: optional edge-aware (normal + depth guided) denoiser, then
// ACES filmic tonemap and gamma encode to sRGB. GLSL3 for textureSize().
export const DISPLAY_FRAGMENT = /* glsl */ `
precision highp float;
uniform sampler2D uAccum;
uniform sampler2D uGBuffer;
uniform vec2 uAccumSize;
uniform float uExposure;
uniform float uSamples;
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

// Alpha of the guide stores whether the primary hit was water (1) or not (0).
float gbufWater(ivec2 p) {
  ivec2 size = textureSize(uGBuffer, 0);
  return texelFetch(uGBuffer, clamp(p, ivec2(0), size - ivec2(1)), 0).a;
}

vec3 acesFilm(vec3 x) {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

float luma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

vec3 decodeNormal(vec3 g) { vec2 p = g.xy * 2.0 - 1.0; return dot(p, p) < 1e-6 ? vec3(0.0, 0.0, 1.0) : normalize(vec3(p, 0.0)); }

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

// Edge-aware filter guided by surface normal + depth: flat faces average wide,
// silhouette and geometry edges are rejected so they stay sharp.
vec3 denoisePass(vec3 src, ivec2 p, int radius, float normalSigma, float depthSigma, float colorSigma) {
  vec3 centerN = decodeNormal(gbuf(p));
  float centerD = gbuf(p).z;
  float centerL = luma(src);
  float spatialDenom = float(radius * radius) + 1.0;
  // Water has a different wave normal every pixel, so the normal/depth/colour
  // gates would refuse to blend it and leave the reflection noise untouched.
  // Widen them for water pixels so the rippled surface averages into one another
  // and the coloured speckle is removed.
  float centerWater = gbufWater(p);
  float nSig = mix(normalSigma, 4.0, centerWater);
  float dSig = mix(depthSigma, max(depthSigma, 0.25), centerWater);
  float cSig = mix(colorSigma, max(colorSigma, 2.0), centerWater);

  vec3 sum = vec3(0.0);
  float weightSum = 0.0;
  for (int dy = -3; dy <= 3; dy++) {
    for (int dx = -3; dx <= 3; dx++) {
      if (abs(dx) > radius || abs(dy) > radius) continue;
      float sp = float(dx * dx + dy * dy);
      vec3 s = fetchAccum(p + ivec2(dx, dy));
      vec3 g = gbuf(p + ivec2(dx, dy));
      float fs = exp(-sp / spatialDenom);
      // matching normals (dot -> 1) keep full weight, differing faces are cut.
      float wNormal = exp(-max(1.0 - dot(centerN, decodeNormal(g)), 0.0) / (nSig * nSig));
      float wDepth = exp(-abs(g.z - centerD) / (dSig * dSig + 1e-4));
      float wColor = exp(-abs(luma(s) - centerL) / (cSig * (centerL + 0.05)));
      float w = fs * wNormal * wDepth * wColor;
      sum += s * w;
      weightSum += w;
    }
  }
  vec3 avg = sum / max(weightSum, 1e-4);
  // Coloured per-pixel speckle is mainly chroma noise. Keep the centre pixel's
  // luminance so edges/highlights stay sharp, but take chroma from the smooth
  // edge-weighted neighbourhood. Right after a (re)start the image is very noisy,
  // so blend toward the fully averaged colour to clean the luminance grain too;
  // as samples accumulate settle on the detail-preserving chroma version.
  vec3 chromaPreserved = max(vec3(centerL) + (avg - vec3(luma(avg))), vec3(0.0));
  float smoothAll = clamp(1.0 - uSamples / 32.0, 0.0, 1.0);
  return mix(chromaPreserved, avg, smoothAll);
}

void main() {
  vec3 c;
  if (uDenoise < 0.5) {
    c = resample();
  } else {
    ivec2 p = ivec2(floor(vUv * uAccumSize));
    // Converge factor: 0 right after a (re)start, 1 when the view is settled.
    float f = clamp(uSamples / 96.0, 0.0, 1.0);
    // Water is a low-frequency surface, so it always gets the widest (7x7)
    // smoothing: the reflection ripples average into each other and the coloured
    // speckle disappears. Land/sky keep the light cleanup (never 0 -> not blocky).
    float centerWater = gbufWater(p);
    // Loose filters while noisy (average freely across neighbours), tightening as
    // the image converges so edges stay crisp once there is little noise to hide.
    int radius = centerWater > 0.5 ? 3 : (uSamples < 24.0 ? 2 : 1);
    // Loose filters while noisy (average freely across neighbours), tightening as
    // the image converges so edges stay crisp once there is little noise to hide.
    float normalSigma = mix(0.7, 0.14, f);
    float depthSigma = mix(0.30, 0.05, f);
    float colorSigma = mix(1.1, 0.2, f);
    c = radius > 0
      ? denoisePass(fetchAccum(p), p, radius, normalSigma, depthSigma, colorSigma)
      : resample();
  }

  if (c.r != c.r || c.g != c.g || c.b != c.b || !(abs(c.r) < 1e8) || !(abs(c.g) < 1e8) || !(abs(c.b) < 1e8)) c = vec3(0.0);
  c = min(max(c, vec3(0.0)), vec3(16.0));
  c = acesFilm(c * uExposure * 0.78);
  fragColor = vec4(pow(c, vec3(1.0 / 2.2)), 1.0);
}
`;

// Screen-space post pass over the finished ray-traced image: bloom, radial
// god rays toward the sun and a lens-flare ghost chain. Reads the tonemapped PT
// result (0..1) so the bright sun/cloud edges drive the glow, matching the BSL
// look without the raster EffectComposer.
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
in vec2 vUv;
out vec4 fragColor;

float luma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

vec3 sampleSource(vec2 uv) {
  return texture(uPT, uv).rgb;
}

vec3 brightPass(vec2 uv) {
  vec3 c = sampleSource(uv);
  float b = smoothstep(0.62, 0.98, luma(c));
  return c * b;
}

// Softer, wider bright source for the god rays. It reads the buffer directly:
// every mip level puts a square block of pixels into the shafts, because the
// source is stretched along the ray. The march uses enough steps and a per
// pixel offset to keep the shafts smooth without that blur.
vec3 rayBright(vec2 uv) {
  vec3 c = texture(uPT, uv).rgb;
  float b = smoothstep(0.45, 0.92, luma(c));
  return c * b;
}

void main() {
  float aspect = uResolution.x / max(uResolution.y, 1.0);
  vec3 base = sampleSource(vUv);

  // Bloom: golden-angle spiral blur of the bright pass.
  vec3 bloom = vec3(0.0);
  if (uBloom > 0.5) {
    float bw = 0.0;
    for (int i = 0; i < 24; i++) {
      float fi = float(i);
      float ang = fi * 2.39996323;
      float r = sqrt((fi + 0.5) / 24.0) * 0.035;
      vec2 uv = vUv + vec2(cos(ang) * r / aspect, sin(ang) * r);
      if (uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0) { bloom += brightPass(uv); bw += 1.0; }
    }
    bloom /= max(bw, 1.0);
  }

  // God rays: march from the pixel toward the sun, accumulating bright taps.
  // Two taps per step (the second half a step further along the ray) smooth the
  // high frequency detail along the ray, so the shafts stay smooth instead of
  // showing individual pixels. The start of the march is offset per pixel by a
  // fixed hash, so the steps do not line up into visible bands.
  vec3 rays = vec3(0.0);
  if (uGodrays > 0.5 && uSunVisible > 0.5) {
    vec2 delta = (uSunScreen - vUv) / 48.0;
    float jitter = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
    vec2 uv = vUv + delta * jitter;
    float illum = 1.0;
    for (int i = 0; i < 48; i++) {
      uv += delta;
      if (uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0) {
        vec3 a = rayBright(uv);
        vec3 b = rayBright(uv + delta * 0.5);
        rays += (a + b) * 0.5 * illum;
      }
      illum *= 0.96;
    }
    rays /= 48.0;
  }

  // Lens flare: ghost chain through the screen centre + halo + starburst.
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
      flare += col * (1.0 - smoothstep(0.0, size, d)) * (0.5 / (1.0 + float(i)));
    }
    float hd = length(vUv - uSunScreen);
    flare += vec3(1.0, 0.7, 0.4) * (1.0 - smoothstep(0.0, 0.03, abs(hd - 0.045))) * 0.4;
    vec2 sd = vUv - uSunScreen;
    float sa = atan(sd.y, sd.x);
    float star = pow(max(0.0, cos(sa * 6.0 + uTime * 0.2)), 24.0) * (1.0 - smoothstep(0.0, 0.12, length(sd)));
    flare += vec3(1.0, 0.8, 0.5) * star * 0.3;
    flare *= uSunVisible;
  }

  vec3 col = base;
  col += bloom * uBloomIntensity * uBloom;
  col += rays * 1.6 * uGodrays;
  col += flare * uFlare;

  col = clamp(col, vec3(0.0), vec3(1.0));
  fragColor = vec4(col, 1.0);
}
`;
