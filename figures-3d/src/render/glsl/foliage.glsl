// How leaves take light, and how trees of one kind differ. Follows light.glsl, which it needs before it.
// `n` is the way one leaf faces, `crown` the way the mass of leaves around it faces, `leafy` 1 for leaf and 0 for wood.
vec3 lightLeaves(vec3 albedo, vec3 n, vec3 crown, float ao, float leafy, vec3 world, vec3 view, float shadow, mat4 vm) {
    vec3 sun = uSunColor * shadow;
    // What comes through a leaf is yellower than what it reflects.
    vec3 through = albedo * vec3(1.7, 1.5, 0.42) * leafy;
    float nl = dot(n, uSunDir), cl = dot(crown, uSunDir), glow = pow(sat(dot(-view, uSunDir)), 5.0);
    // Leaves in a spray lie many ways, so light wraps some way round them.
    vec3 c = albedo / PI * sun * sat(mix(nl, cl, 0.3) * 0.8 + 0.2);
    c += through / PI * sun * sat(0.42 - 0.6 * nl) * (0.45 + 1.5 * glow);
    vec3 sky = skyLight(normalize(n + crown));
    c += (albedo * 1.15 + through * 0.25) / PI * sky * ao;
    // Sunlight that neighbouring leaves have already scattered: a green half-light that reaches deep into a crown.
    float day = sat(uSunDir.y * 5.0 + 0.1) * sat(dot(uSunColor, vec3(0.2)));
    c += albedo / PI * uSunColor * vec3(0.19, 0.235, 0.078) * day * (0.5 + 0.5 * ao) * (0.7 + 0.3 * cl);
    // A thin waxy shine on single leaves.
    c += sun * ggx(n, view, uSunDir, 0.5) * 0.028 * leafy;
    vec3 pv = (vm * vec4(world, 1.0)).xyz, nvw = (vm * vec4(n, 0.0)).xyz;
    c += (albedo + through * 0.3) / PI * lampLight(pv, nvw) * mix(1.0, ao, 0.6);
    return clamp(c, 0.0, 400.0);
}
// `tree` holds a chance that stays with this tree, whether it has begun to turn, and how closely others stand round it.
vec3 treeColour(vec3 albedo, vec3 tree, float leafy, vec3 world) {
    float grey = dot(albedo, vec3(0.3, 0.6, 0.1));
    vec3 c = albedo * mix(vec3(0.8, 0.89, 0.95), vec3(1.16, 1.06, 0.86), tree.x);
    float patchy = 0.5 + 0.5 * smoothstep(0.35, 0.65, texture2D(tNoise, world.xy * 0.11 + world.z * 0.07).r);
    c = mix(c, grey * mix(vec3(2.5, 1.45, 0.22), vec3(2.6, 0.95, 0.16), tree.x), tree.y * leafy * patchy);
    // Quieter and bluer with distance.
    float away = smoothstep(70.0, 360.0, distance(cameraPosition, world));
    return mix(c, dot(c, vec3(0.3, 0.6, 0.1)) * vec3(0.43, 0.7, 0.73), away * 0.7);
}
// In a closed wood the sky, and a low sun, reach only the upper part of each crown. `up` is height in the wood, 0..1.
float canopySky(float up, float crowd) { return mix(1.0, 0.22 + 0.78 * smoothstep(0.15, 0.95, up), crowd); }
float canopySun(float up, float crowd) { float edge = 0.72 - 0.5 * sat(uSunDir.y); return mix(1.0, smoothstep(edge - 0.3, edge + 0.2, up), crowd * 0.9); }
