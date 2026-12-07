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

uint gSeed;

uint pcgHash(uint v) {
  uint state = v * 747796405u + 2891336453u;
  uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

float random01() {
  gSeed = pcgHash(gSeed);
  return min(float(gSeed) * (1.0 / 4294967296.0), 0.99999994);
}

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

// Radix base Van der Corput: low-discrepancy sequence used for the subpixel
// jitter so the noise converges as an even dithered grid instead of clumps.
float halton(uint p, uint base) {
  float inv = 1.0 / float(base);
  float f = inv;
  float r = 0.0;
  for (int i = 0; i < 24; i++) {
    if (p == 0u) break;
    r += f * float(p - (p / base) * base);
    p /= base;
    f *= inv;
  }
  return r;
}

void orthonormalBasis(vec3 n, out vec3 tangent, out vec3 bitangent) {
  vec3 helper = abs(n.y) < 0.999 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
  tangent = normalize(cross(helper, n));
  bitangent = cross(n, tangent);
}

vec3 cosineHemisphere(vec3 n) {
  vec3 t, b;
  orthonormalBasis(n, t, b);
  float r1 = random01();
  float r2 = random01();
  float radius = sqrt(r1);
  float phi = 2.0 * PI * r2;
  return normalize(t * (radius * cos(phi)) + b * (radius * sin(phi)) + n * sqrt(max(0.0, 1.0 - r1)));
}

vec3 coneDirection(vec3 dir, float angularRadius) {
  vec3 t, b;
  orthonormalBasis(dir, t, b);
  float r = sqrt(random01()) * angularRadius;
  float phi = 2.0 * PI * random01();
  return normalize(dir + (t * cos(phi) + b * sin(phi)) * r);
}

vec3 safeDirection(vec3 d) {
  return vec3(
    abs(d.x) < 1e-6 ? 1e-6 : d.x,
    abs(d.y) < 1e-6 ? 1e-6 : d.y,
    abs(d.z) < 1e-6 ? 1e-6 : d.z
  );
}

vec3 rayDirection(vec2 jitteredPixel) {
  vec2 ndc = (jitteredPixel / uRenderSize) * 2.0 - 1.0;
  return normalize(uCamForward + ndc.x * uTanHalfFov * uAspect * uCamRight + ndc.y * uTanHalfFov * uCamUp);
}

// Analytic water surface: a few travelling sine waves give a perturbed normal so
// the path-traced lake reflects the sky/sun with shimmer instead of a flat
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

  for (int i = 0; i < 256; i++) {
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
// queries (voxel hit, sky, torch flames). The path tracer and the ray tracer
// are built on it. The guide-buffer pass stays on COMMON, it only needs the
// camera and the volume.
const SCENE =
  COMMON +
  /* glsl */ `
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
// How deep the light is traced. The path tracer spends one bounce per step,
// the ray tracer spends one indirect ray per step.
uniform int uMaxBounces;
// Luminance clamp for a single sample. Lower while the camera moves: one fresh
// sample per frame is very noisy, and a bright firefly stays visible in a moving
// picture for as long as it is on screen.
uniform float uSampleClamp;

// kind: 0 miss, 1 voxel, 2 water surface, 3 torch flame
struct Hit {
  int kind;
  float t;
  vec3 normal;
  vec3 albedo;
  vec3 emission;
};

bool occluded(vec3 worldOrigin, vec3 dir, float maxDistance) {
  float t; ivec3 c; vec3 n; vec3 a;
  return dda(worldOrigin - uGridOrigin, dir, maxDistance, t, c, n, a);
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
// and negatives: a single bad sample used to get written into the accumulation
// and then stick + spread through the bilinear reprojection, showing up as
// persistent black/white speckles (notably over water and underwater).
vec3 clampRadiance(vec3 r) {
  if (r.x != r.x) r.x = 0.0;
  if (r.y != r.y) r.y = 0.0;
  if (r.z != r.z) r.z = 0.0;
  r = max(r, vec3(0.0));
  float luma = dot(r, vec3(0.2126, 0.7152, 0.0722));
  float limit = max(uSampleClamp, 0.05);
  if (luma > limit) r *= limit / luma;
  return min(r, vec3(limit * 3.0));
}

// Light sanitiser for values read back from the accumulation buffer: kill NaN/
// inf (which would otherwise persist and get smeared by the bilinear
// reprojection) but keep legitimately bright HDR values for the bloom.
vec3 sanitizeHistory(vec3 c) {
  if (c.x != c.x) c.x = 0.0;
  if (c.y != c.y) c.y = 0.0;
  if (c.z != c.z) c.z = 0.0;
  return clamp(c, vec3(0.0), vec3(64.0));
}
`;

export const TRACE_FRAGMENT =
  SCENE +
  /* glsl */ `
uniform sampler2D uPrev;
uniform int uSampleIndex;
uniform float uBlend;
// Previous-frame camera basis, used to reproject the accumulated buffer onto the
// current view so camera motion does not smear stale pixels (no ghost) while the
// history still smooths the per-frame noise.
uniform vec3 uPrevCamPos;
uniform vec3 uPrevCamForward;
uniform vec3 uPrevCamRight;
uniform vec3 uPrevCamUp;
uniform float uPrevTanHalfFov;
uniform float uPrevAspect;
uniform float uReproject;
// Blend used for water pixels. The CPU scales it down when several samples are
// traced in one frame, so the frame still moves the water by the same amount
// while the samples of that frame average each other (less grain, same motion).
uniform float uWaterBlend;

const int MAX_STEPS = 8;
// Fraction of the darkest neighbouring history a new sample may not fall below.
// Removes isolated black speckle while real shadow edges keep their contrast.
const float DARK_SAMPLE_LIFT = 0.5;

out vec4 fragColor;

// Depth-aware fetch of the accumulation buffer (the targets are NearestFilter
// float32, so we filter by hand to avoid the OES_texture_float_linear
// dependency). RGB is the colour, A stores encoded primary distance for the
// temporal depth-rejection.
//
// The four texels around the wanted position can belong to different surfaces.
// Blending them (a plain bilinear fetch) mixes a foreground colour into the
// background and leaves a ghost behind, so instead take the texel whose stored
// primary distance is closest to the distance the surface should have.
vec4 fetchAccumClosest(sampler2D tex, vec2 uv, float expectDist, out float depthErr) {
  vec2 px = uv * uRenderSize - 0.5;
  ivec2 i = ivec2(floor(px));
  ivec2 mx = ivec2(uRenderSize) - 1;
  vec4 best = vec4(0.0);
  float bestErr = 1.0e9;
  for (int dy = 0; dy <= 1; dy++) {
    for (int dx = 0; dx <= 1; dx++) {
      ivec2 p = clamp(i + ivec2(dx, dy), ivec2(0), mx);
      vec4 t = texelFetch(tex, p, 0);
      float err = abs(t.a * DEPTH_RANGE - expectDist);
      if (err < bestErr) {
        bestErr = err;
        best = t;
      }
    }
  }
  depthErr = bestErr;
  return best;
}

// Single-sample MIS across the sun + every torch (balance heuristic). Each
// bounce contributes the one direct-light estimate it picked, weighted by its
// importance and divided by the sampling probability: unbiased, but much less
// noisy than always summing the sun plus a random torch.
vec3 directDiffuse(vec3 p, vec3 n, vec3 alb) {
  float sunNd = max(dot(n, uLightDir), 0.0);
  float wSun = dot(uLightColor, vec3(1.0)) * sunNd;

  float wT[5];
  float sumT = 0.0;
  bool torchOn = dot(uTorchColor, vec3(1.0)) > 0.0;
  for (int k = 0; k < TORCH_COUNT; k++) {
    if (torchOn) {
      vec3 lp = uTorchPos[k] - p;
      float d2 = dot(lp, lp);
      vec3 ld = lp * inversesqrt(d2);
      wT[k] = dot(uTorchColor, vec3(1.0)) * max(dot(n, ld), 0.0) / (d2 + 1.0);
    } else {
      wT[k] = 0.0;
    }
    sumT += wT[k];
  }

  float total = wSun + sumT;
  if (total <= 0.0) return vec3(0.0);

  float xi = random01() * total;
  vec3 radiance = vec3(0.0);

  if (xi < wSun) {
    vec3 sd = coneDirection(uLightDir, uSunRadius);
    float ndl = dot(n, sd);
    if (ndl > 0.0 && !occluded(p + n * SHADOW_EPSILON, sd, 1000.0)) {
      vec3 c = uLightColor * (ndl / PI) * alb * waterAttenuation(p, sd);
      radiance = c * (total / max(wSun, 1e-4));
    }
  } else {
    float acc = wSun;
    int chosen = -1;
    for (int k = 0; k < TORCH_COUNT; k++) {
      acc += wT[k];
      if (xi < acc) { chosen = k; break; }
    }
    if (chosen >= 0 && torchOn) {
      vec3 lp = uTorchPos[chosen] - p;
      float d2 = dot(lp, lp);
      float dd = sqrt(d2);
      vec3 ld = lp / dd;
      float ndl = dot(n, ld);
      if (ndl > 0.0 && !occluded(p + n * SHADOW_EPSILON, ld, dd - 0.2)) {
        vec3 c = uTorchColor * (ndl / (d2 + 1.0)) * (5.0 / PI) * alb;
        radiance = c * (total / max(wT[chosen], 1e-4));
      }
    }
  }
  return radiance;
}

// Lifts a history value up to the darkest of its 8 neighbours in the previous
// buffer. An isolated black texel (one unlucky sample at a silhouette or on a
// shadow edge) is otherwise carried forward and reads as a black dot while the
// camera moves. Only the lower bound is applied, so sun glints and highlights stay.
vec3 neighbourMin(sampler2D tex, vec2 texel) {
  ivec2 size = ivec2(uRenderSize);
  ivec2 c = ivec2(floor(texel));
  vec3 lo = vec3(1e9);
  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      if (dx == 0 && dy == 0) continue;
      ivec2 p = clamp(c + ivec2(dx, dy), ivec2(0), size - 1);
      lo = min(lo, sanitizeHistory(texelFetch(tex, p, 0).rgb));
    }
  }
  return lo;
}

vec3 tracePath(vec3 origin, vec3 direction, out float primaryT, out bool primaryWater) {
  vec3 ro = origin;
  vec3 rd = direction;
  vec3 throughput = vec3(1.0);
  vec3 radiance = vec3(0.0);
  bool submerged = uWaterOn > 0.5 && origin.y < uWaterY;
  primaryT = 1e9;
  primaryWater = false;

  for (int bounce = 0; bounce < MAX_STEPS; bounce++) {
    if (bounce >= uMaxBounces) break;
    Hit hit = intersectScene(ro, rd);
    // First hit defines the primary surface point used for temporal reprojection.
    if (bounce == 0) {
      primaryT = hit.kind == 0 ? 1e9 : hit.t;
      primaryWater = hit.kind == 2;
    }
    if (submerged) throughput *= exp(-uWaterAbsorb * min(hit.t, 16.0));

    if (hit.kind == 0) {
      radiance += throughput * (submerged ? uWaterAmbient : skyRadiance(rd, true));
      break;
    }

    vec3 p = ro + rd * hit.t;

    if (hit.kind == 3) {
      radiance += throughput * hit.emission;
      break;
    }

    if (hit.kind == 2) {
      bool fromAbove = rd.y < 0.0;
      vec3 wn = normalize(hit.normal);
      vec3 n = fromAbove ? wn : -wn;
      float eta = fromAbove ? 1.0 / 1.333 : 1.333;
      vec3 refracted = refract(rd, n, eta);
      bool totalInternal = dot(refracted, refracted) < 1e-8;
      float cosI = abs(dot(rd, n));
      float fresnel = totalInternal ? 1.0 : fresnelDielectric(cosI, eta);
      float reflectance = clamp(0.22 + 0.78 * fresnel, 0.0, 1.0);

      // Soft, broad specular sparkle: low amplitude and wide so glints shimmer
      // smoothly instead of pinning sharp coloured dots on the ripples.
      if (fromAbove && dot(rd, n) < 0.0) {
        vec3 hv = normalize(uLightDir - rd);
        float glint = pow(max(dot(n, hv), 0.0), 90.0);
        if (glint > 1e-4 && !occluded(p + n * SHADOW_EPSILON, uLightDir, 1000.0)) {
          radiance += throughput * uLightColor * glint * 1.0;
        }
        vec3 reflDir0 = reflect(rd, n);
        float sunSpec = pow(max(dot(reflDir0, uLightDir), 0.0), 28.0);
        radiance += throughput * uLightColor * sunSpec * 0.15;
      }

      // Deterministic split instead of a random reflect-or-refract pick: the
      // surface always gives a mirror reflection (weight reflectance, traced
      // onward) plus a transmitted murky tint (weight 1-reflectance, folded in
      // as ambient). Picking one branch at random per sample flickered the
      // colour between warm sky and cool water and left a steady coloured
      // speckle that temporal/spatial filtering could not remove.
      radiance += throughput * (1.0 - reflectance) * uWaterAmbient;
      rd = reflect(rd, n);
      ro = p + n * SHADOW_EPSILON;
      throughput *= reflectance;
      continue;
    }

    vec3 n = hit.normal;
    vec3 albedo = hit.albedo;

    radiance += throughput * directDiffuse(p, n, albedo);

    // Russian roulette: keep a higher survival floor and start later so colour
    // from lit surfaces (redstone, torches) carries through more bounces and
    // bleeds onto neighbours instead of dying at the first dark bounce.
    throughput *= albedo;
    float survive = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.15, 1.0);
    if (bounce > 2 && random01() > survive) break;
    throughput /= survive;
    rd = cosineHemisphere(n);
    ro = p + n * SHADOW_EPSILON;
  }
  return radiance;
}

void main() {
  gSeed = pcgHash(uint(gl_FragCoord.x) + uint(gl_FragCoord.y) * 9781u + uint(uSampleIndex) * 6271u);
  vec2 jitter = vec2(
    fract(halton(uint(uSampleIndex) + 1u, 2u) + gl_FragCoord.x * 0.6180339887),
    fract(halton(uint(uSampleIndex) + 1u, 3u) + gl_FragCoord.y * 0.7548776662)
  );
  vec2 pixel = gl_FragCoord.xy - 0.5 + jitter;
  vec3 dir = rayDirection(pixel);

  float primaryT;
  bool primaryWater;
  vec3 sampleRadiance = clampRadiance(tracePath(uCamPos, dir, primaryT, primaryWater));
  // The neighbouring history only says something about the current view while it
  // is the same view. During a reprojection it belongs to another camera and
  // would tint the fresh sample with a colour of the wrong surface.
  if (uReproject < 0.5) {
    sampleRadiance = max(sampleRadiance, neighbourMin(uPrev, gl_FragCoord.xy) * DARK_SAMPLE_LIFT);
  }

  // Encode the primary distance into the accumulation alpha so next frame can
  // validate the reprojected history (reject on big depth change = disocclusion).
  float depthCode = primaryT < 1.0e8 ? min(primaryT, DEPTH_RANGE) / DEPTH_RANGE : 1.0;

  // Temporal reprojection: reconstruct the primary hit's world position and
  // project it through the camera the history belongs to, to find where that
  // surface was on screen in that picture. Sampling the history there (instead
  // of the same pixel) keeps the smoothing when the camera moves without
  // smearing stale pixels.
  // Sky misses get a large distance so the view direction is preserved.
  vec3 previous;
  float blend = uBlend;
  if (uReproject > 0.5) {
    bool valid = false;
    float tReproj = primaryT < 1.0e8 ? primaryT : DEPTH_RANGE;
    vec3 world = uCamPos + dir * tReproj;
    vec3 rel = world - uPrevCamPos;
    float z = dot(rel, uPrevCamForward);
    if (z > 1e-3) {
      float ndcX = dot(rel, uPrevCamRight) / (z * uPrevTanHalfFov * uPrevAspect);
      float ndcY = dot(rel, uPrevCamUp) / (z * uPrevTanHalfFov);
      vec2 uv = vec2(ndcX, ndcY) * 0.5 + 0.5;
      if (uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0) {
        // Distance from the history camera to the surface, the same quantity the
        // history stores in its alpha channel.
        float expectDist = length(rel);
        float depthErr;
        vec4 h = fetchAccumClosest(uPrev, uv, expectDist, depthErr);
        // Depth-reject: the surface that is visible now must be the one that was
        // stored there. A different distance means another object covered it or
        // was in front of it, so reusing that colour would ghost.
        if (depthErr <= max(2.5, expectDist * 0.05)) {
          previous = sanitizeHistory(h.rgb);
          valid = true;
        }
      }
    }
    if (!valid) {
      // Nothing trustworthy to reuse (the surface was revealed by the move).
      // Showing the fresh sample alone is the only ghost-free option; keeping any
      // stale pixel here leaves a trail of the old view behind.
      previous = vec3(0.0);
      blend = 1.0;
    }
  } else {
    previous = sanitizeHistory(texelFetch(uPrev, ivec2(gl_FragCoord.xy), 0).rgb);
  }

  if (primaryWater) blend = max(blend, uWaterBlend);
  vec3 accumulated = mix(previous, sampleRadiance, blend);
  fragColor = vec4(clamp(accumulated, vec3(0.0), vec3(64.0)), depthCode);
}
`;

// Deterministic ray tracer.
//
// The path tracer resolves the light with random samples, so a single frame is
// noisy (the grain) and the picture has to be accumulated over many frames.
// This pass makes the same lighting decisions without any randomness: the sun
// gets a fixed set of shadow rays, every torch one shadow ray, and the indirect
// light a fixed set of rays over the hemisphere. One frame is therefore already
// the final image - no grain at all, and the picture while the camera moves is
// exactly the picture at rest.
//
// Given up against the path tracer: the colour bleeding of the deep bounces
// (the indirect light carries one bounce of colour) and the multiple mirror
// bounces (only the water reflects).
export const RAY_FRAGMENT =
  SCENE +
  /* glsl */ `
out vec4 fragColor;

const int RAY_SUN_SAMPLES = 4;

// Fixed directions inside a cone: a Vogel disc, so the shadow of the sun gets
// a soft edge without any randomness.
vec3 fixedConeDirection(vec3 dir, float angularRadius, int index, int count) {
  vec3 t, b;
  orthonormalBasis(dir, t, b);
  float fi = float(index);
  float r = sqrt((fi + 0.5) / float(count)) * angularRadius;
  float phi = fi * 2.39996323;
  return normalize(dir + (t * cos(phi) + b * sin(phi)) * r);
}

// Fixed cosine weighted directions over the hemisphere of a normal.
vec3 fixedHemisphere(vec3 n, int index, int count) {
  vec3 t, b;
  orthonormalBasis(n, t, b);
  float fi = float(index);
  float r = sqrt((fi + 0.5) / float(count));
  float phi = fi * 2.39996323;
  return normalize(t * (r * cos(phi)) + b * (r * sin(phi)) + n * sqrt(max(0.0, 1.0 - r * r)));
}

// Direct light: one shadow ray per light. The sun uses a few rays inside its
// disc, so its shadow gets a penumbra.
vec3 rayDirect(vec3 p, vec3 n, vec3 albedo) {
  vec3 radiance = vec3(0.0);
  float sunNd = max(dot(n, uLightDir), 0.0);
  if (sunNd > 0.0 && dot(uLightColor, vec3(1.0)) > 0.0) {
    float visible = 0.0;
    for (int i = 0; i < RAY_SUN_SAMPLES; i++) {
      vec3 sd = fixedConeDirection(uLightDir, uSunRadius, i, RAY_SUN_SAMPLES);
      if (!occluded(p + n * SHADOW_EPSILON, sd, 1000.0)) visible += 1.0;
    }
    radiance += uLightColor * (sunNd / PI) * albedo * (visible / float(RAY_SUN_SAMPLES)) * waterAttenuation(p, uLightDir);
  }
  if (dot(uTorchColor, vec3(1.0)) > 0.0) {
    for (int k = 0; k < TORCH_COUNT; k++) {
      vec3 lp = uTorchPos[k] - p;
      float d2 = max(dot(lp, lp), 1e-4);
      vec3 ld = lp * inversesqrt(d2);
      float ndl = max(dot(n, ld), 0.0);
      if (ndl <= 0.0) continue;
      if (!occluded(p + n * SHADOW_EPSILON, ld, sqrt(d2) - 0.2)) {
        radiance += uTorchColor * (ndl / (d2 + 1.0)) * (5.0 / PI) * albedo;
      }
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
  if (ndl > 0.0 && !occluded(p + n * SHADOW_EPSILON, uLightDir, 1000.0)) {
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
    if (glint > 1e-4 && !occluded(p + n * SHADOW_EPSILON, uLightDir, 1000.0)) {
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

// Screen-space post pass over the finished path-traced image: bloom, radial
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
// Mip level of the source used for the god-ray march. The shafts are a stretched
// copy of the bright area around the sun, so a blurred mip keeps single hot
// pixels from turning into blocky streaks.
uniform float uRayLod;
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

// Softer, wider bright source for the god rays, read from a blurred mip. The
// tight threshold of the bloom pass picks up single hot pixels of the sky and
// clouds; stretching those along the ray is what turns the shafts into blocky
// pixel streaks.
vec3 rayBright(vec2 uv) {
  vec3 c = textureLod(uPT, uv, uRayLod).rgb;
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
  // showing individual pixels.
  vec3 rays = vec3(0.0);
  if (uGodrays > 0.5 && uSunVisible > 0.5) {
    vec2 delta = (uSunScreen - vUv) / 16.0;
    vec2 uv = vUv;
    float illum = 1.0;
    for (int i = 0; i < 16; i++) {
      uv += delta;
      if (uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0) {
        vec3 a = rayBright(uv);
        vec3 b = rayBright(uv + delta * 0.5);
        rays += (a + b) * 0.5 * illum;
      }
      illum *= 0.88;
    }
    rays /= 16.0;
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
