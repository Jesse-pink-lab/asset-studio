#include <common>
#include <shadowmap_pars_vertex>
uniform float uTime;
varying vec3 vW;
varying vec3 vN;
varying vec2 vUv;
varying vec4 vC;
#ifdef WIND
uniform float uWind;
#endif
void main() {
    vUv = uv;
    vC = vec4(color.rgb * color.rgb, color.a);
    vec3 p = position;
#ifdef USE_INSTANCING
    mat4 place = modelMatrix * instanceMatrix;
#else
    mat4 place = modelMatrix;
#endif
    vec4 world = place * vec4(p, 1.0);
    vec3 nw = normalize((place * vec4(normal, 0.0)).xyz);
#ifdef WIND
    // Cloth: UV y runs from the fixed edge (0) to the free one (1).
    float loose = uv.y * uv.y;
    float w = sin(uTime * 2.6 + world.x * 1.9 + world.z * 1.3 - uv.y * 3.0) + 0.6 * sin(uTime * 4.7 + world.x * 3.7 + world.z * 2.9);
    world.xyz += nw * w * loose * uWind;
    nw = normalize(nw + vec3(cos(uTime * 2.6 + world.x * 1.9 + world.z * 1.3 - uv.y * 3.0) * loose * uWind * 2.2, 0.0, 0.0));
#endif
    vW = world.xyz;
    vN = nw;
    vec3 transformedNormal = (viewMatrix * vec4(nw, 0.0)).xyz;
    vec4 mvPosition = viewMatrix * world;
    gl_Position = projectionMatrix * mvPosition;
    #include <shadowmap_vertex>
}
