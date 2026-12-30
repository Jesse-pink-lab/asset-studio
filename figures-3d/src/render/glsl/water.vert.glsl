#include <common>
#include <shadowmap_pars_vertex>
varying vec3 vW;
varying vec3 vFlow;
varying vec2 vS;
varying vec4 vClip;
varying vec4 vC;
void main() {
    vec4 world = modelMatrix * vec4(position, 1.0);
    vW = world.xyz;
    vFlow = normal;
    vS = uv;
    vC = color;
    vec3 transformedNormal = (viewMatrix * vec4(0.0, 1.0, 0.0, 0.0)).xyz;
    vec4 mvPosition = viewMatrix * world;
    vClip = projectionMatrix * mvPosition;
    gl_Position = vClip;
    #include <shadowmap_vertex>
}
