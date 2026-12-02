import { VOXEL_GRID } from "./voxel-volume";

export const FULLSCREEN_VERTEX = /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = position.xy * 0.5 + 0.5;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}
`;

export const TRACE_FRAGMENT = /* glsl */ `
uniform sampler2D uPrev;
uniform sampler3D uVolume;
uniform vec3 uGridOrigin;
uniform vec3 uCamPos;
uniform vec3 uCamForward;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform float uTanHalfFov;
uniform float uAspect;
uniform vec2 uRenderSize;
uniform int uSampleIndex;
uniform vec3 uLightDir;
uniform vec3 uLightColor;
uniform float uSunRadius;
uniform vec3 uSkyHorizon;
uniform vec3 uSkyZenith;
uniform vec3 uGroundColor;
uniform float uWaterOn;
uniform float uWaterY;
uniform vec3 uWaterAbsorb;
uniform vec3 uWaterAmbient;
uniform vec3 uTorchPos[5];
uniform vec3 uTorchColor;
uniform vec3 uTorchEmission;

const ivec3 GRID = ivec3(${VOXEL_GRID.x}, ${VOXEL_GRID.y}, ${VOXEL_GRID.z});
const float PI = 3.14159265358979;
const int MAX_PATH_STEPS = 12;
const int MAX_DIFFUSE_BOUNCES = 4;
const float SHADOW_EPSILON = 0.002;
const float TORCH_FLAME_RADIUS = 0.12;
const float WATER_HALF_EXTENT = 36.0;
const float SAMPLE_CLAMP = 12.0;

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

bool solidAt(ivec3 c) {
  return texelFetch(uVolume, c, 0).a > 0.5;
}

// Amanatides-Woo voxel traversal. Origin and hit positions are in grid space.
bool traverseVoxels(vec3 origin, vec3 direction, float maxT, out float hitT, out ivec3 hitCell, out vec3 hitNormal) {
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
  if (solidAt(cell)) {
    hitT = tEnter;
    hitCell = cell;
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
    if (solidAt(cell)) {
      hitCell = cell;
      return true;
    }
  }
  return false;
}

bool occluded(vec3 worldOrigin, vec3 dir, float maxDistance) {
  float hitT;
  ivec3 cell;
  vec3 normal;
  return traverseVoxels(worldOrigin - uGridOrigin, dir, maxDistance, hitT, cell, normal);
}

// kind: 0 miss, 1 voxel, 2 water surface, 3 torch flame
struct Hit {
  int kind;
  float t;
  vec3 normal;
  vec3 albedo;
  vec3 emission;
};

Hit intersectScene(vec3 ro, vec3 rd) {
  Hit hit;
  hit.kind = 0;
  hit.t = 1e9;
  hit.normal = vec3(0.0, 1.0, 0.0);
  hit.albedo = vec3(0.0);
  hit.emission = vec3(0.0);

  float voxelT;
  ivec3 cell;
  vec3 voxelNormal;
  if (traverseVoxels(ro - uGridOrigin, rd, hit.t, voxelT, cell, voxelNormal)) {
    hit.kind = 1;
    hit.t = voxelT;
    hit.normal = voxelNormal;
    hit.albedo = texelFetch(uVolume, cell, 0).rgb;
  }

  if (uWaterOn > 0.5 && abs(rd.y) > 1e-6) {
    float waterT = (uWaterY - ro.y) / rd.y;
    if (waterT > 1e-4 && waterT < hit.t) {
      vec3 p = ro + rd * waterT;
      if (abs(p.x) < WATER_HALF_EXTENT && abs(p.z) < WATER_HALF_EXTENT) {
        hit.kind = 2;
        hit.t = waterT;
        hit.normal = vec3(0.0, 1.0, 0.0);
      }
    }
  }

  if (dot(uTorchEmission, vec3(1.0)) > 0.0) {
    for (int k = 0; k < 5; k++) {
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

vec3 skyRadiance(vec3 d) {
  if (d.y < 0.0) return uGroundColor;
  vec3 c = mix(uSkyHorizon, uSkyZenith, smoothstep(0.0, 0.6, d.y));
  float sunAmount = max(dot(d, uLightDir), 0.0);
  c += uLightColor * (0.15 * pow(sunAmount, 8.0) + 6.0 * smoothstep(0.9998, 0.9999, sunAmount));
  return c;
}

float fresnelDielectric(float cosI, float eta) {
  float sin2T = eta * eta * (1.0 - cosI * cosI);
  float cosT = sqrt(max(0.0, 1.0 - sin2T));
  float rs = (eta * cosI - cosT) / (eta * cosI + cosT);
  float rp = (cosI - eta * cosT) / (cosI + eta * cosT);
  return 0.5 * (rs * rs + rp * rp);
}

vec3 tracePath(vec3 origin, vec3 direction) {
  vec3 ro = origin;
  vec3 rd = direction;
  vec3 throughput = vec3(1.0);
  vec3 radiance = vec3(0.0);
  bool submerged = uWaterOn > 0.5 && origin.y < uWaterY;
  int diffuseBounces = 0;

  for (int bounce = 0; bounce < MAX_PATH_STEPS; bounce++) {
    Hit hit = intersectScene(ro, rd);
    if (submerged) throughput *= exp(-uWaterAbsorb * min(hit.t, 40.0));

    if (hit.kind == 0) {
      radiance += throughput * (submerged ? uWaterAmbient : skyRadiance(rd));
      break;
    }

    vec3 p = ro + rd * hit.t;

    if (hit.kind == 3) {
      radiance += throughput * hit.emission;
      break;
    }

    if (hit.kind == 2) {
      bool fromAbove = rd.y < 0.0;
      vec3 n = fromAbove ? vec3(0.0, 1.0, 0.0) : vec3(0.0, -1.0, 0.0);
      float eta = fromAbove ? 1.0 / 1.333 : 1.333;
      vec3 refracted = refract(rd, n, eta);
      bool totalInternal = dot(refracted, refracted) < 1e-8;
      float reflectance = totalInternal ? 1.0 : fresnelDielectric(abs(rd.y), eta);
      if (totalInternal || random01() < reflectance) {
        rd = reflect(rd, n);
        ro = p + n * SHADOW_EPSILON;
      } else {
        rd = normalize(refracted);
        ro = p - n * SHADOW_EPSILON;
        submerged = rd.y < 0.0;
      }
      continue;
    }

    vec3 n = hit.normal;
    vec3 albedo = hit.albedo;

    vec3 sunDir = coneDirection(uLightDir, uSunRadius);
    float sunCos = dot(n, sunDir);
    if (sunCos > 0.0 && !occluded(p + n * SHADOW_EPSILON, sunDir, 1000.0)) {
      vec3 sunAttenuation = vec3(1.0);
      if (submerged) {
        float depth = max(uWaterY - p.y, 0.0);
        sunAttenuation = exp(-uWaterAbsorb * depth / max(sunDir.y, 0.05));
      }
      radiance += throughput * albedo * uLightColor * sunAttenuation * (sunCos / PI);
    }

    if (dot(uTorchColor, vec3(1.0)) > 0.0) {
      int k = min(int(random01() * 5.0), 4);
      vec3 toTorch = uTorchPos[k] - p;
      float dist2 = dot(toTorch, toTorch);
      float dist = sqrt(dist2);
      vec3 torchDir = toTorch / dist;
      float torchCos = dot(n, torchDir);
      if (torchCos > 0.0 && !occluded(p + n * SHADOW_EPSILON, torchDir, dist - 0.2)) {
        radiance += throughput * albedo * uTorchColor * (torchCos / (dist2 + 1.0)) * (5.0 / PI);
      }
    }

    if (diffuseBounces >= MAX_DIFFUSE_BOUNCES) break;
    diffuseBounces++;
    throughput *= albedo;
    if (diffuseBounces > 2) {
      float survive = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.02, 1.0);
      if (random01() > survive) break;
      throughput /= survive;
    }
    rd = cosineHemisphere(n);
    ro = p + n * SHADOW_EPSILON;
  }
  return radiance;
}

void main() {
  gSeed = pcgHash(uint(gl_FragCoord.x) + uint(gl_FragCoord.y) * 9781u + uint(uSampleIndex) * 6271u);
  vec2 pixel = gl_FragCoord.xy - 0.5 + vec2(random01(), random01());
  vec2 ndc = (pixel / uRenderSize) * 2.0 - 1.0;
  vec3 dir = normalize(uCamForward + ndc.x * uTanHalfFov * uAspect * uCamRight + ndc.y * uTanHalfFov * uCamUp);
  vec3 radianceSample = min(tracePath(uCamPos, dir), vec3(SAMPLE_CLAMP));

  vec3 previous = texelFetch(uPrev, ivec2(gl_FragCoord.xy), 0).rgb;
  vec3 accumulated = uSampleIndex == 0 ? radianceSample : mix(previous, radianceSample, 1.0 / float(uSampleIndex + 1));
  gl_FragColor = vec4(accumulated, 1.0);
}
`;

export const DISPLAY_FRAGMENT = /* glsl */ `
uniform sampler2D uAccum;
uniform vec2 uAccumSize;
uniform float uExposure;
uniform float uSamples;
varying vec2 vUv;

vec3 fetchAccum(ivec2 p) {
  ivec2 maxP = ivec2(uAccumSize) - 1;
  return max(texelFetch(uAccum, clamp(p, ivec2(0), maxP), 0).rgb, vec3(0.0));
}

vec3 acesFilm(vec3 x) {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

// Edge-aware box filter: smooths grain while few samples are accumulated,
// weighting neighbours by luminance difference so lit edges stay sharp.
vec3 filteredAccum(ivec2 p, int radius) {
  vec3 center = fetchAccum(p);
  float centerLuma = dot(center, vec3(0.2126, 0.7152, 0.0722));
  vec3 sum = vec3(0.0);
  float weightSum = 0.0;
  for (int dy = -3; dy <= 3; dy++) {
    for (int dx = -3; dx <= 3; dx++) {
      if (abs(dx) > radius || abs(dy) > radius) continue;
      vec3 s = fetchAccum(p + ivec2(dx, dy));
      float luma = dot(s, vec3(0.2126, 0.7152, 0.0722));
      float w = 1.0 / (1.0 + edgeSensitivity * abs(luma - centerLuma) / (centerLuma + 0.05));
      sum += s * w;
      weightSum += w;
    }
  }
  return sum / weightSum;
}

void main() {
  int radius = uSamples < 64.0 ? 3 : uSamples < 256.0 ? 2 : uSamples < 1024.0 ? 1 : 0;
  float edgeSensitivity = mix(1.25, 8.0, smoothstep(32.0, 256.0, uSamples));
  vec3 c;
  if (radius > 0) {
    c = filteredAccum(ivec2(floor(vUv * uAccumSize)), radius);
  } else {
    vec2 coord = vUv * uAccumSize - 0.5;
    ivec2 base = ivec2(floor(coord));
    vec2 f = coord - vec2(base);
    c = mix(
      mix(fetchAccum(base), fetchAccum(base + ivec2(1, 0)), f.x),
      mix(fetchAccum(base + ivec2(0, 1)), fetchAccum(base + ivec2(1, 1)), f.x),
      f.y
    );
  }
  c = acesFilm(c * uExposure);
  gl_FragColor = vec4(pow(c, vec3(1.0 / 2.2)), 1.0);
}
`;
