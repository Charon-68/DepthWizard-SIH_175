// What runs on the graphics card. Places are metres from the middle of the photo, y is up.

const WAVE = `
uniform float uWave;       // how far the change has come, 0 to 1
uniform float uScan;       // 1: window by window, 0: a ring that grows from the middle
uniform sampler2D uOrder;  // when each place is reached by the windows
float reached(vec2 uv) {
  float at = mix(length(uv - 0.5) * 1.41, texture(uOrder, uv).r, uScan);
  float wide = mix(0.45, 0.03, uScan);
  float x = clamp((uWave * (1.0 + wide) - at) / wide, 0.0, 1.0);
  return x * x * (3.0 - 2.0 * x);
}
`;

const RISE = `
uniform vec2 uLift;   // share of the height above ground, before and after the change
uniform vec2 uGround; // share of the terrain, before and after the change
vec2 shares(vec2 uv) {
  float r = reached(uv);
  return vec2(mix(uLift.x, uLift.y, r), mix(uGround.x, uGround.y, r));
}
`;

const HEAD = `
precision highp float;
precision highp int;
precision highp sampler2D;
`;

const SCREEN = `
vec3 toScreen(vec3 linear) {
  linear = max(linear, 0.0);
  return mix(linear * 12.92, 1.055 * pow(linear, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, linear));
}
`;

export const SHEET = {
  vertex: `${HEAD}
uniform mat4 projectionMatrix;
uniform mat4 viewMatrix;
uniform vec2 uSize;
uniform vec2 uCells;
uniform float uGap;   // metres that the sheet floats above its place
uniform float uFoot;  // where the cut edge ends
${WAVE}${RISE}
in vec2 cell;
in vec2 level;  // height above ground, terrain
in vec3 wall;   // side it faces (-1 for a top), 1 for the lower end of a cut edge, 1 for a cut edge
out vec2 vUv;
out vec3 vPlace;
flat out vec3 vWall;
void main() {
  vUv = cell / uCells;
  vec2 share = shares(vUv);
  float y = dot(level, share) + uGap;
  if (wall.y > 0.5) y = uFoot + uGap;
  vPlace = vec3((vUv.x - 0.5) * uSize.x, y, (vUv.y - 0.5) * uSize.y);
  vWall = wall;
  gl_Position = projectionMatrix * viewMatrix * vec4(vPlace, 1.0);
}
`,
  fragment: `${HEAD}${WAVE}${RISE}${SCREEN}
uniform vec2 uSize;
uniform vec2 uCells;
uniform vec3 uSun;
uniform float uGap;
uniform float uShade;
uniform ivec2 uPaint;      // colours before and after: 0 photo, 1 patches, 2 height, 3 kinds, 4 difference
uniform vec2 uTop;         // the height at the end of the colours
uniform sampler2D uPhoto;
uniform sampler2D uPatches;
uniform sampler2D uKinds;
uniform sampler2D uTable;
uniform sampler2D uFacing; // slope of the height above ground, and of the terrain
uniform sampler2D uSky;
uniform sampler2D uCeiling;
uniform sampler2D uAbove;
uniform sampler2D uDifference;
uniform vec4 uWindow;      // the window that is being read: left, top, right, bottom
uniform float uHasWindow;
uniform vec3 uMark;
uniform vec3 uHaze;
uniform vec3 uEye;
uniform float uFar;
uniform vec2 uKeep;        // only this share of the width is drawn
uniform float uAlpha;
in vec2 vUv;
in vec3 vPlace;
flat in vec3 vWall;
out vec4 colour;

uniform float uGain;
// Photos from above are often dull. A small lift of colour, and about the same light for all.
vec3 graded(vec3 photo) {
  float grey = dot(photo, vec3(0.2126, 0.7152, 0.0722));
  vec3 rich = max(mix(vec3(grey), photo, 1.16), 0.0) * uGain;
  return rich / (1.0 + 0.34 * rich * rich);
}
vec3 kindColour(vec2 uv) {
  vec3 k = texture(uKinds, uv).rgb;
  k = pow(k, vec3(3.0)); k /= max(k.r + k.g + k.b, 1e-4);
  return k.r * vec3(0.80, 0.76, 0.66) + k.g * vec3(0.72, 0.13, 0.07) + k.b * vec3(0.05, 0.27, 0.10);
}
vec3 paint(int which, vec2 uv, vec2 at) {
  vec3 photo = texture(uPhoto, uv).rgb;
  if (which == 0) return graded(photo);
  float grey = dot(photo, vec3(0.25, 0.65, 0.1));
  float detail = 0.62 + 0.9 * sqrt(grey);
  if (which == 1) return mix(texture(uPatches, at).rgb, photo, 0.10) * detail;
  if (which == 2) {
    float h = texture(uAbove, at).r;
    return texture(uTable, vec2(clamp(max(h, 0.0) / uTop.x, 0.004, 0.996), 0.5)).rgb * (0.90 + 0.40 * sqrt(grey));
  }
  if (which == 3) return kindColour(at) * detail;
  float d = clamp(texture(uDifference, at).r / 10.0, -1.0, 1.0);
  vec3 base = vec3(0.80, 0.82, 0.82);
  return d > 0.0 ? mix(base, vec3(0.70, 0.12, 0.05), pow(d, 0.7)) : mix(base, vec3(0.03, 0.17, 0.48), pow(-d, 0.7));
}
float sunlit(vec2 uv, float level) {
  float above = texture(uCeiling, uv).r;
  return smoothstep(-0.7, 0.7, level - above);
}
vec2 sideOf(float number) {
  int side = int(number + 0.5);
  return side == 0 ? vec2(0, -1) : side == 1 ? vec2(1, 0) : side == 2 ? vec2(0, 1) : vec2(-1, 0);
}
void main() {
  if (vUv.x < uKeep.x || vUv.x > uKeep.y) discard;
  float r = reached(vUv);
  vec2 share = shares(vUv);
  float level = vPlace.y - uGap;
  vec3 base;
  float light;
  if (vWall.x < -0.5) {
    base = mix(paint(uPaint.x, vUv, vUv), paint(uPaint.y, vUv, vUv), r);
    vec4 facing = texture(uFacing, vUv);
    vec2 rise = facing.rg * share.x + facing.ba * share.y;
    vec3 normal = normalize(vec3(-rise.x, 1.0, -rise.y));
    float sun = max(dot(normal, uSun), 0.0) * sunlit(vUv, level + 0.05);
    float sky = mix(1.0, texture(uSky, vUv).r, share.x);
    light = 0.50 * sky * sky + 0.80 * sun;
    bool plain = uPaint.x == 0 && uPaint.y == 0;
    light = mix(1.0, light * 1.10, (plain ? 0.72 : 0.80) * uShade);
  } else {
    vec2 side = sideOf(vWall.x);
    vec2 inside = clamp(vUv - side * 1.2 / uCells, 0.001, 0.999);
    vec2 outside = clamp(vUv + side * 1.6 / uCells, 0.001, 0.999);
    // A slanted wall is made of small steps. Its light follows its direction over a few metres.
    vec2 way = side;
    if (vWall.z < 0.5) {
      vec2 e = 2.6 / uCells;
      vec2 fall = vec2(texture(uAbove, vUv - vec2(e.x, 0)).r - texture(uAbove, vUv + vec2(e.x, 0)).r,
        texture(uAbove, vUv - vec2(0, e.y)).r - texture(uAbove, vUv + vec2(0, e.y)).r);
      way = normalize(normalize(fall + 1e-4) + 0.25 * side);
      inside = clamp(vUv - way * 1.8 / uCells, 0.001, 0.999);
      outside = clamp(vUv + way * 1.8 / uCells, 0.001, 0.999);
    }
    float sun = max(way.x * uSun.x + way.y * uSun.z, 0.0);
    if (vWall.z > 0.5) {
      // The cut edge of the model: a calm section, like a block of earth.
      float deep = clamp((dot(vec2(texture(uAbove, inside).r, 0.0), share) - level) / 60.0, 0.0, 1.0);
      base = mix(vec3(0.30, 0.36, 0.40), vec3(0.17, 0.215, 0.245), deep);
      light = 0.72 + 0.42 * sun;
    } else {
      // A photo from above does not show walls. They take the colours of the few metres around.
      vec3 around = uPaint.y == 0 && uPaint.x == 0 ? graded(textureLod(uPhoto, inside, 4.6).rgb)
        : mix(paint(uPaint.x, inside, inside), paint(uPaint.y, inside, inside), r);
      base = mix(vec3(0.60, 0.58, 0.55), around, 0.72);
      float sky = texture(uSky, outside).r;
      light = 0.42 * sky + 0.12 + 0.78 * sun * sunlit(outside, level);
    }
  }
  vec3 result = base * light;
  float border = min(abs(vUv.x - uKeep.x) + step(uKeep.x, 0.001), abs(vUv.x - uKeep.y) + step(0.999, uKeep.y));
  if (vWall.x < -0.5) result = mix(uMark, result, smoothstep(0.0012, 0.0022, border));
  if (uHasWindow > 0.001 && vWall.x < -0.5) {
    vec2 a = vUv - uWindow.xy, b = uWindow.zw - vUv;
    float inside = min(min(a.x, a.y), min(b.x, b.y));
    float pixel = max(fwidth(vUv.x), fwidth(vUv.y));
    float line = 1.0 - smoothstep(1.6 * pixel, 2.8 * pixel, abs(inside));
    result = mix(result, inside > 0.0 ? result * 1.12 : result, uHasWindow);
    result = mix(result, uMark, line * uHasWindow);
  }
  float far = length(vPlace - uEye) / uFar;
  result = mix(result, uHaze, 0.20 * (1.0 - exp(-far * far)));
  colour = vec4(toScreen(result), uAlpha);
}
`,
};

// Up to which height each cell lies in the shadow of what stands towards the sun.
export const CEILING = {
  vertex: `${HEAD}
out vec2 vUv;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  vUv = p;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
`,
  fragment: `${HEAD}${WAVE}${RISE}
uniform sampler2D uLevels; // height above ground, terrain
uniform vec2 uSize;
uniform vec3 uSun;
in vec2 vUv;
out vec4 colour;
void main() {
  vec2 way = normalize(uSun.xz);
  float drop = uSun.y / length(uSun.xz);
  float best = -1e4;
  float far = 1.6;
  for (int i = 0; i < 72; i++) {
    vec2 uv = vUv + way * far / uSize;
    if (uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0) break;
    float h = dot(texture(uLevels, uv).rg, shares(uv));
    best = max(best, h - far * drop);
    far += 0.9 + far * 0.028;
  }
  colour = vec4(best, 0.0, 0.0, 1.0);
}
`,
};

// The elevation model as it is: one flat top for each cell of 30 m.
export const BLOCKS = {
  vertex: `${HEAD}
uniform mat4 projectionMatrix;
uniform mat4 viewMatrix;
uniform vec2 uSize;
uniform vec2 uCount;
uniform float uFoot;
uniform float uGrow;
uniform float uClose; // 1 closes the gaps between the blocks
uniform float uDown;
in vec3 position;
in vec3 normal;
in vec3 block; // column, row, height
out vec3 vPlace;
out vec3 vNormal;
out float vHeight;
void main() {
  vec2 each = uSize / uCount;
  float at = length((block.xy + 0.5) / uCount - 0.5) * 1.41;
  float grow = clamp((uGrow * 1.5 - at) / 0.5, 0.0, 1.0);
  grow = grow * grow * (3.0 - 2.0 * grow);
  float wide = mix(0.86, 1.0, uClose);
  vec2 place = (block.xy + 0.5 + position.xz * wide) * each - 0.5 * uSize;
  float top = mix(uFoot, block.z, grow);
  vPlace = vec3(place.x, position.y > 0.0 ? top : uFoot, place.y);
  vPlace.y -= uDown;
  vNormal = normal;
  vHeight = block.z;
  gl_Position = projectionMatrix * viewMatrix * vec4(vPlace, 1.0);
}
`,
  fragment: `${HEAD}${SCREEN}
uniform vec3 uSun;
uniform vec2 uRange;
uniform sampler2D uTable;
uniform float uAlpha;
uniform vec3 uHaze;
uniform vec3 uEye;
uniform float uFar;
in vec3 vPlace;
in vec3 vNormal;
in float vHeight;
out vec4 colour;
void main() {
  float t = (vHeight - uRange.x) / max(uRange.y - uRange.x, 1.0);
  vec3 base = texture(uTable, vec2(mix(0.06, 0.94, t), 0.5)).rgb;
  float light = vNormal.y > 0.5 ? 1.0 : 0.52 + 0.38 * max(dot(vNormal, uSun), 0.0);
  vec3 result = base * light;
  float far = length(vPlace - uEye) / uFar;
  result = mix(result, uHaze, 0.20 * (1.0 - exp(-far * far)));
  colour = vec4(toScreen(result), uAlpha);
}
`,
};

// A soft shadow under the model, so that it stands somewhere.
export const FLOOR = {
  vertex: `${HEAD}
uniform mat4 projectionMatrix;
uniform mat4 viewMatrix;
uniform vec2 uSize;
uniform float uLevel;
in vec3 position;
out vec2 vAt;
void main() {
  vAt = position.xz * uSize * 1.7;
  gl_Position = projectionMatrix * viewMatrix * vec4(vAt.x, uLevel, vAt.y, 1.0);
}
`,
  fragment: `${HEAD}
uniform vec2 uSize;
uniform float uStrength;
uniform float uSoft;
in vec2 vAt;
out vec4 colour;
void main() {
  vec2 d = abs(vAt - vec2(-0.02, 0.03) * uSize) - 0.5 * uSize + uSoft * 0.5;
  float away = length(max(d, 0.0)) + min(max(d.x, d.y), 0.0);
  float a = 1.0 - smoothstep(-uSoft * 0.5, uSoft, away);
  colour = vec4(0.09, 0.16, 0.20, a * a * uStrength);
}
`,
};
