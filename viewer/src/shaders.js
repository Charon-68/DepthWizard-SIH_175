// What runs on the graphics card. Places are metres from the north-west corner of the photo, and
// heights are map heights. Only the last step of the vertex shaders turns them into the scene.

const START = `
precision highp float;
precision highp int;
precision highp sampler2D;
`;

const TO_SCENE = `
uniform mat4 projectionMatrix;
uniform mat4 viewMatrix;
uniform vec2 uTile;   // metres
uniform vec2 uSize;   // metres
uniform float uFloor; // map height of the floor
uniform float uRaise; // scene metres per map metre: more than 1 is exaggerated
out vec3 vPlace;
out vec2 vCell;
vec4 toScene(vec2 cell, float level) {
  vec2 place = min(cell * uTile, uSize);
  vCell = cell;
  vPlace = vec3(place.x, level, place.y);
  return projectionMatrix * viewMatrix
    * vec4(place.x - 0.5 * uSize.x, (level - uFloor) * uRaise, place.y - 0.5 * uSize.y, 1.0);
}
`;

const PAINT = `
uniform vec2 uSize;
uniform vec2 uTile;
uniform float uFloor;
uniform float uRaise;
uniform vec3 uEye;       // the camera, in scene metres
uniform vec3 uSun;       // towards the sun
uniform float uShading;  // 0 while the scene rises, then 1
uniform int uMode;       // 0 photo, 1 height, 2 slope, 3 difference, 4 uncertainty
uniform vec2 uRange;     // map heights at the ends of the height colours
uniform sampler2D uPhoto;
uniform sampler2D uTable;
uniform sampler2D uSky;     // how much sky each tile sees
uniform sampler2D uCeiling; // up to which height each tile is in shadow
uniform vec4 uLine;      // measured line: start x, z and end x, z
uniform vec3 uMark;      // its colour
uniform float uHasLine;
uniform vec3 uHaze;
uniform float uFar;
in vec3 vPlace;
in vec2 vCell;
out vec4 colour;

vec3 tableColour(float t, int row) {
  float x = (clamp(t, 0.0, 1.0) * 255.0 + 0.5) / 256.0;
  return texture(uTable, vec2(x, (float(row) + 0.5) / float(textureSize(uTable, 0).y))).rgb;
}

// Share of sunlight at a height above a point, smooth between the four tiles around it.
float sunlit(vec2 cell, float level) {
  vec2 p = cell - 0.5;
  ivec2 low = ivec2(floor(p));
  vec2 part = p - vec2(low);
  ivec2 last = textureSize(uCeiling, 0) - 1;
  float soft = 0.35 * max(uTile.x, uTile.y) / uRaise;
  vec4 above;
  for (int i = 0; i < 4; i++) {
    ivec2 tile = clamp(low + ivec2(i & 1, i >> 1), ivec2(0), last);
    above[i] = smoothstep(-soft, soft, level - texelFetch(uCeiling, tile, 0).r);
  }
  return mix(mix(above.x, above.y, part.x), mix(above.z, above.w, part.x), part.y);
}

// The measured line lies on roofs, walls and ground alike. Its width is in screen pixels.
vec3 withLine(vec3 base) {
  if (uHasLine < 0.5) return base;
  vec2 p = vPlace.xz - uLine.xy;
  vec2 along = uLine.zw - uLine.xy;
  float t = clamp(dot(p, along) / max(dot(along, along), 1e-9), 0.0, 1.0);
  vec2 off = p - along * t;
  float pixel = max(length(vec2(dFdx(vPlace.x), dFdx(vPlace.z))),
    length(vec2(dFdy(vPlace.x), dFdy(vPlace.z))));
  float away = length(off) / max(pixel, 1e-9);
  base = mix(base, vec3(1.0), 0.85 * (1.0 - smoothstep(2.6, 3.6, away)));
  return mix(base, uMark, 1.0 - smoothstep(1.4, 2.2, away));
}

vec4 finish(vec3 linear) {
  vec3 place = vec3(vPlace.x - 0.5 * uSize.x, (vPlace.y - uFloor) * uRaise,
    vPlace.z - 0.5 * uSize.y);
  float far = length(place - uEye) / uFar;
  linear = mix(linear, uHaze, 0.4 * (1.0 - exp(-far * far)));
  linear = withLine(linear);
  vec3 screen = mix(linear * 12.92, 1.055 * pow(max(linear, 0.0), vec3(1.0 / 2.4)) - 0.055,
    step(0.0031308, linear));
  return vec4(screen, 1.0);
}
`;

export const TOPS = {
  vertex: `${START}${TO_SCENE}
in vec2 cell;
in float level;
void main() { gl_Position = toScene(cell, level); }
`,
  fragment: `${START}${PAINT}
uniform sampler2D uFacing; // rise per metre to the east and to the south
uniform sampler2D uValues; // height, slope and difference on their colour scales
uniform sampler2D uDoubt;  // uncertainty on its scale, and whether it is known
uniform sampler2D uPlaces; // 1 where something could land
uniform vec2 uPlacesScale; // the places leave out what is left of a cell at the end of the map
uniform float uHasPlaces;
uniform vec3 uPlace;       // their colour
uniform vec4 uPick;        // the pixel that was read: its west, north, east and south border
void main() {
  vec2 uv = vPlace.xz / uSize;
  vec2 rise = texture(uFacing, uv).rg * uRaise;
  vec3 normal = normalize(vec3(-rise.x, 1.0, -rise.y));
  float sun = max(dot(normal, uSun), 0.0) * sunlit(vCell, vPlace.y + 0.02 * uTile.x / uRaise);
  float light = 0.5 * texture(uSky, uv).r + 0.78 * sun;
  vec3 base;
  if (uMode == 0) {
    // The photo already holds the light of its own day, so only half as much is added.
    base = texture(uPhoto, uv).rgb * mix(1.0, light * 1.1, 0.6 * uShading);
  } else {
    vec4 values = texture(uValues, uv);
    float t = uMode == 1 ? values.r : uMode == 2 ? values.g : values.b;
    base = tableColour(t, uMode - 1);
    if (uMode == 3 && values.a < 0.5) base = vec3(0.32);
    if (uMode == 4) {
      vec2 doubt = texture(uDoubt, uv).rg;
      base = doubt.g < 0.5 ? vec3(0.32) : tableColour(doubt.r, 3);
    }
    base *= mix(1.0, light * 1.02, 0.85 * uShading);
  }
  if (uHasPlaces > 0.5) {
    vec2 at = uv * uPlacesScale;
    float place = max(at.x, at.y) < 1.0 ? texture(uPlaces, at).r : 0.0;
    // Stripes and a white rim, so that nobody has to tell the green from a lawn.
    float stripe = abs(fract((vPlace.x + vPlace.z) / (0.018 * max(uSize.x, uSize.y))) * 2.0 - 1.0);
    base = mix(base, uPlace, smoothstep(0.4, 0.6, place) * (stripe > 0.5 ? 0.78 : 0.42));
    base = mix(base, vec3(0.95), smoothstep(0.1, 0.3, place) * (1.0 - smoothstep(0.5, 0.7, place)));
  }
  vec2 border = min(vPlace.xz - uPick.xy, uPick.zw - vPlace.xz) / max(fwidth(vPlace.xz), 1e-9);
  float inside = min(border.x, border.y);
  if (inside > -2.0) {
    base = mix(base, uMark, smoothstep(-2.0, -1.0, inside) * (1.0 - smoothstep(0.5, 1.5, inside)));
  }
  colour = finish(base);
}
`,
};

const SIDE = `
in vec4 place; // column, row, height, height above the foot of the wall
in vec4 kind;  // the side it faces, and 1 at the edge of the data
flat out vec2 vSide;
vec2 sideOf(float number) {
  int side = int(number + 0.5);
  return side == 0 ? vec2(0, -1) : side == 1 ? vec2(1, 0) : side == 2 ? vec2(0, 1) : vec2(-1, 0);
}
`;

export const WALLS = {
  vertex: `${START}${TO_SCENE}${SIDE}
flat out float vCut;
out float vRise;
void main() {
  vSide = sideOf(kind.x);
  vCut = kind.y;
  vRise = place.w;
  gl_Position = toScene(place.xy, place.z);
}
`,
  fragment: `${START}${PAINT}
uniform vec3 uWall;
uniform vec3 uCutColour;
uniform float uBlur;        // photo detail level that is a few metres wide
uniform sampler2D uOutward; // where the ground falls, over a few metres
flat in vec2 vSide;
flat in float vCut;
in float vRise;
void main() {
  vec2 grid = uSize / uTile;
  vec2 way = vSide;
  if (vCut < 0.5) way = normalize(texture(uOutward, vCell / grid).rg + 0.2 * vSide);
  vec2 outside = vCell + 0.5 * vSide + 0.8 * way;
  float sun = max(way.x * uSun.x + way.y * uSun.z, 0.0);
  float sky = mix(texture(uSky, outside / grid).r, 1.0,
    1.0 - exp(-vRise * uRaise / (6.0 * max(uTile.x, uTile.y))));
  if (vCut < 0.5) sun *= sunlit(outside, vPlace.y); else sky = 0.85;
  // One soft tone per wall: a photo from above does not show what the wall looks like. Most of the
  // tone is the average colour of the few metres around, so that the sides of trees stay trees.
  vec3 around = textureLod(uPhoto, (vCell - vSide) / grid, uBlur).rgb;
  vec3 base = vCut > 0.5 ? uCutColour : mix(uWall, around, 0.72);
  if (uMode == 1 && vCut < 0.5) {
    base = tableColour((vPlace.y - uRange.x) / (uRange.y - uRange.x), 0);
  } else if (uMode == 2 && vCut < 0.5) {
    base = tableColour(1.0, 1);
  } else if (uMode >= 3 && vCut < 0.5) {
    base = vec3(0.42);
  }
  colour = finish(base * mix(0.8, 0.52 * sky + 0.75 * sun, uShading));
}
`,
};

// The plate below everything. It shows only where the map has a gap.
export const FLOOR = {
  vertex: `${START}${TO_SCENE}
in vec2 cell;
void main() { gl_Position = toScene(cell, uFloor); }
`,
  fragment: `${START}${PAINT}
uniform vec3 uCutColour;
void main() {
  float stripe = fract((vCell.x + vCell.y) / 8.0);
  float edge = fwidth((vCell.x + vCell.y) / 8.0);
  float line = smoothstep(0.5 - edge, 0.5 + edge, abs(stripe * 2.0 - 1.0));
  colour = finish(uCutColour * mix(0.75, 0.55, line * clamp(1.0 - edge * 2.0, 0.0, 1.0)));
}
`,
};

// Flat water over the flooded tiles. Whatever stands higher hides it, as it is drawn last.
const WATER_PAINT = `
uniform highp usampler2D uPass; // per tile, the stored number that the water has to pass
uniform uint uLimit;            // the water has passed all numbers below this one
uniform vec3 uWater;
void fill(vec2 place) {
  ivec2 tile = clamp(ivec2(place / uTile), ivec2(0), textureSize(uPass, 0) - 1);
  if (texelFetch(uPass, tile, 0).r >= uLimit) discard;
  colour = vec4(finish(uWater).rgb, 0.62);
}
`;

export const WATER = {
  vertex: `${START}${TO_SCENE}
in vec2 cell;
uniform float uLevel;
void main() { gl_Position = toScene(cell, uLevel); }
`,
  fragment: `${START}${PAINT}${WATER_PAINT}
void main() { fill(vPlace.xz); }
`,
};

// The side of the water where the data ends: from the top of the cut edge up to the level.
export const WATER_EDGE = {
  vertex: `${START}${TO_SCENE}${SIDE}
uniform float uLevel;
void main() {
  vSide = sideOf(kind.x);
  gl_Position = toScene(place.xy, place.w > 0.0 ? min(place.z, uLevel) : uLevel);
}
`,
  fragment: `${START}${PAINT}${WATER_PAINT}
flat in vec2 vSide;
void main() { fill(vPlace.xz - 0.5 * vSide * uTile); }
`,
};

export const BACKDROP = {
  vertex: `${START}
uniform mat4 uFromScreen;
out vec3 vRay;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2)) * 2.0 - 1.0;
  vec4 far = uFromScreen * vec4(p, 1.0, 1.0);
  vRay = far.xyz / far.w;
  gl_Position = vec4(p, 1.0, 1.0);
}
`,
  fragment: `${START}
uniform vec3 uEye;
uniform vec3 uHigh;
uniform vec3 uHorizon;
uniform vec3 uLow;
in vec3 vRay;
out vec4 colour;
void main() {
  float up = normalize(vRay - uEye).y;
  vec3 c = up > 0.0 ? mix(uHorizon, uHigh, 1.0 - exp(-up * 3.5))
    : mix(uHorizon, uLow, 1.0 - exp(up * 6.0));
  float noise = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
  colour = vec4(c + (noise - 0.5) / 255.0, 1.0); // the noise hides bands in the gradient
}
`,
};

// Drawn once per map: the share of the sky above each tile, from the horizon in 16 directions.
export const SKY = {
  vertex: `${START}
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2)) * 2.0 - 1.0;
  gl_Position = vec4(p, 0.0, 1.0);
}
`,
  fragment: `${START}
uniform sampler2D uHeights;
uniform vec2 uTile;
uniform float uLift;
out vec4 colour;
void main() {
  ivec2 here = ivec2(gl_FragCoord.xy);
  ivec2 last = textureSize(uHeights, 0) - 1;
  float level = texelFetch(uHeights, here, 0).r;
  float seen = 0.0;
  for (int d = 0; d < 16; d++) {
    float turn = 6.2831853 * (float(d) + 0.5) / 16.0;
    vec2 way = vec2(cos(turn), sin(turn));
    float horizon = 0.0;
    float far = 1.0;
    for (int s = 0; s < 12; s++) {
      vec2 off = way * far;
      ivec2 there = here + ivec2(floor(off + 0.5));
      if (any(lessThan(there, ivec2(0))) || any(greaterThan(there, last))) break;
      float rise = (texelFetch(uHeights, there, 0).r - level) * uLift;
      horizon = max(horizon, rise / length(off * uTile));
      far = far * 1.35 + 0.5;
    }
    seen += 1.0 - horizon / sqrt(1.0 + horizon * horizon);
  }
  colour = vec4(vec3(seen / 16.0), 1.0);
}
`,
};
