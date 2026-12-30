// Trunks lean with the gusts, boughs roll and leaves flutter. Shared by leaves and bark.
#include <common>
#include <shadowmap_pars_vertex>
uniform float uTime;
uniform float uSway;
uniform sampler2D tNoise;
varying vec3 vW;
varying vec3 vN;
varying vec2 vUv;
varying vec4 vC;
varying float vUp;
varying vec3 vTree; // a chance that stays with this tree, whether it is turning, how crowded it stands
void main() {
    vUv = uv;
    vC = vec4(color.rgb * color.rgb, color.a);
    vec4 world = modelMatrix * vec4(position, 1.0);
    vec3 origin = modelMatrix[3].xyz;
    // The forest hides two facts in the tree's depth against its width (src/world/forest.ts).
    float squeeze = 1.0 - length(modelMatrix[2].xyz) / length(modelMatrix[0].xyz), turning = step(0.035, squeeze);
    vTree = vec3(fract(sin(dot(floor(origin.xz * 3.0), vec2(12.99, 78.23))) * 43758.5), turning, clamp((squeeze - 0.05 * turning) * 50.0, 0.0, 1.0));
    float h = max(position.y, 0.0);
    vUp = min(h / 14.0, 1.0);
    // Gusts cross the valley as patches of a slow noise.
    float gust = textureLod(tNoise, world.xz * 0.0045 - uTime * vec2(0.021, 0.008), 0.0).r;
    float g = smoothstep(0.3, 0.8, gust);
    vec2 dir = vec2(0.94, 0.34);
    float lean = h * h * 0.0011 * uSway * (0.4 + 1.6 * g) * (0.75 + 0.35 * sin(uTime * 1.1 + origin.x * 0.3 + origin.z * 0.2));
    float bough = sin(uTime * 1.7 + world.x * 0.55 + world.z * 0.43 + world.y * 0.5) * 0.045 * uSway * (0.35 + g) * smoothstep(0.5, 4.0, h);
#ifdef LEAF
    float quiver = sin(uTime * 5.3 + world.x * 5.1 + world.z * 4.3 + world.y * 4.7) + 0.6 * sin(uTime * 8.9 + world.x * 11.0 - world.z * 9.0 + world.y * 7.0);
    float fl = quiver * 0.011 * (0.25 + 1.3 * g) * uSway;
    world.y += fl + bough * 0.6;
    world.xz += dir.yx * fl;
#endif
    world.xz += dir * (lean + bough);
    vW = world.xyz;
    vN = normalize((modelMatrix * vec4(normal, 0.0)).xyz);
    vec3 transformedNormal = (viewMatrix * vec4(vN, 0.0)).xyz;
    vec4 mvPosition = viewMatrix * world;
    gl_Position = projectionMatrix * mvPosition;
    #include <shadowmap_vertex>
}
