// A distant tree: an upright card that turns to the camera and shows the two pictures nearest to the side it is seen from.
#include <common>
#include <shadowmap_pars_vertex>
attribute vec4 plant; // row of its kind, turn, spare, spare
uniform vec3 uFrom;
uniform float uZoom;
uniform float uReach;
uniform vec4 uKinds[KINDS]; // half width, height, reach
varying vec3 vW;
varying vec2 vUvA;
varying vec2 vUvB;
varying vec3 vTree;
varying vec4 vPose; // blend of the two pictures, height in the crown 0..1, sine and cosine of the turn
void main() {
    vec3 origin = modelMatrix[3].xyz;
    vec4 kind = uKinds[int(plant.x + 0.5)];
    float wide = length(modelMatrix[0].xyz), high = length(modelMatrix[1].xyz), far = distance(origin + vec3(0.0, 5.0, 0.0), uFrom) * uZoom / kind.z;
    float squeeze = 1.0 - length(modelMatrix[2].xyz) / wide, turning = step(0.035, squeeze);
    vTree = vec3(fract(sin(dot(floor(origin.xz * 3.0), vec2(12.99, 78.23))) * 43758.5), turning, clamp((squeeze - 0.05 * turning) * 50.0, 0.0, 1.0));
    vec2 to = normalize(cameraPosition.xz - origin.xz + 1e-4);
    float y = position.y * (1.0 + SUNK) - SUNK;
    vec3 world = origin + vec3(to.y, 0.0, -to.x) * position.x * kind.x * wide + vec3(0.0, y * kind.y * high, 0.0);
    float side = fract((atan(to.x, to.y) - plant.y) / 6.2831853) * SIDES, a = floor(side), b = mod(a + 1.0, SIDES);
    vec2 cell = vec2(position.x * 0.4925 + 0.5, (position.y - 0.5) * 0.985 + 0.5);
    float row = 1.0 - (plant.x + 1.0) / float(KINDS);
    vUvA = vec2((a + cell.x) / SIDES, row + cell.y / float(KINDS));
    vUvB = vec2((b + cell.x) / SIDES, row + cell.y / float(KINDS));
    vPose = vec4(smoothstep(0.25, 0.75, side - a), max(y, 0.0), sin(plant.y), cos(plant.y));
    vW = world;
    vec3 transformedNormal = vec3(0.0, 0.0, 1.0);
    vec4 mvPosition = viewMatrix * vec4(world, 1.0);
    gl_Position = projectionMatrix * mvPosition;
    // Near trees are drawn as solids instead.
    if (far < uReach) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    #include <shadowmap_vertex>
}
