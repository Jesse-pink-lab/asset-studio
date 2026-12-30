#include <common>
#include <shadowmap_pars_vertex>
varying vec3 vW;
varying vec3 vN;
varying vec3 vC;
void main() {
    vec4 world = modelMatrix * vec4(position, 1.0);
    vW = world.xyz;
    vN = normal;
    vC = color.rgb;
    vec3 transformedNormal = (viewMatrix * vec4(normal, 0.0)).xyz;
    vec4 mvPosition = viewMatrix * world;
    gl_Position = projectionMatrix * mvPosition;
    #include <shadowmap_vertex>
}
