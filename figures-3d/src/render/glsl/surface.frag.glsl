uniform sampler2D tDetail;
uniform sampler2D tPhoto;
vec3 photo(vec2 uv) { vec3 c = texture2D(tPhoto, uv).rgb; return c * c * 3.0; }
#if defined(RUBBLE) || defined(DAUB)
uniform sampler2D tLayer;
#endif
#ifdef RUBBLE
uniform sampler2D tLayerPhoto;
#endif
uniform float uClipY;
uniform float uMoss;
uniform float uWet;
uniform float uThin;
uniform float uBump;
uniform float uRough;
uniform float uGlowPower;
varying vec3 vW;
varying vec3 vN;
varying vec2 vUv;
varying vec4 vC;

void main() {
    if (vW.y < uClipY) discard;
    vec3 view = normalize(cameraPosition - vW);
    vec3 n = normalize(vN);
#ifdef TWO_SIDED
    if (dot(n, view) < 0.0) n = -n;
#endif
    vec3 geo = n;
    // Multisampled edges can extrapolate past a triangle, so colours are clamped before use.
    vec3 tint = clamp(vC.rgb, 0.0, 1.0);
    Surface s;
    s.ao = clamp(vC.a, 0.03, 1.0); s.spec = 0.04; s.thin = 0.0; s.thinColor = vec3(0.0); s.emit = vec3(0.0); s.rough = 0.9;
    s.albedo = tint; s.normal = n;
    vec4 big = texture2D(tNoise, vW.xz * 0.031 + vW.y * 0.043);
    vec4 mid = texture2D(tNoise, vW.zx * 0.17 + vW.y * 0.21);

#if defined(WOOD)
    vec2 wu = vUv * vec2(1.05, 0.62);
    vec4 d = texture2D(tDetail, wu);
    s.normal = bendNormal(n, vW, vUv, unpackXY(d) * 1.0, view);
    float cav = smoothstep(0.15, 0.8, d.b);
    s.albedo = tint * mix(vec3(1.0), photo(wu), 0.95) * mix(0.4, 1.08, cav);
    // Weathering greys whatever faces the sky.
    float grey = sat(0.55 * smoothstep(0.1, 0.9, geo.y) + 0.5 * smoothstep(0.5, 0.8, mid.r));
    float lum = dot(s.albedo, vec3(0.3, 0.5, 0.2));
    s.albedo = mix(s.albedo, vec3(lum) * vec3(1.12, 1.06, 0.98) * 1.2, grey * 0.55);
    s.rough = mix(0.86, 0.68, d.a);
#elif defined(PLASTER)
    vec4 d = texture2D(tDetail, vUv * 0.42);
    vec4 e = texture2D(tDetail, vUv.yx * 1.31 + 0.3);
    s.normal = bendNormal(n, vW, vUv, unpackXY(d) * 1.1 + unpackXY(e) * 0.5, view);
    float stain = smoothstep(0.38, 0.75, big.g * 0.6 + mid.r * 0.5);
    // Lime wash over clay daub: it flakes in patches, mostly low down and where damp gathers.
    float chip = smoothstep(0.5, 0.2, d.a) * smoothstep(0.42, 0.66, mid.g * 0.6 + big.r * 0.55);
    vec3 lime = tint * mix(vec3(1.0), photo(vUv * 0.42), 0.35) * mix(0.93, 1.04, e.a);
    s.albedo = mix(lime, tint * vec3(0.6, 0.47, 0.34) * mix(0.8, 1.15, e.a), chip);
    s.albedo *= mix(vec3(1.0), vec3(0.76, 0.68, 0.56), stain * 0.6);
    s.rough = 0.94;
#elif defined(STONE)
    vec4 d = texture2D(tDetail, vUv * 1.15);
    vec4 e = texture2D(tDetail, vUv * 0.33 + 0.7);
    s.normal = bendNormal(n, vW, vUv, unpackXY(d) * 1.1 + unpackXY(e) * 0.8, view);
    s.albedo = tint * mix(vec3(1.0), photo(vUv * 1.15), 0.9) * mix(0.78, 1.18, e.a) * mix(0.75, 1.08, d.b);
    float moss = smoothstep(0.42, 0.72, mid.g * 0.55 + big.r * 0.45 + 0.24 * geo.y) * smoothstep(-0.35, 0.55, geo.y) * uMoss;
    s.albedo = mix(s.albedo, vec3(0.07, 0.1, 0.022) * mix(0.6, 1.9, d.a), moss * 0.85);
    // Dark and glossy at the waterline.
    float wet = smoothstep(0.75, 0.05, vW.y + (mid.r - 0.5) * 0.5) * uWet;
    s.albedo *= mix(1.0, 0.42, wet);
    s.rough = mix(0.88, 0.32, wet);
#elif defined(OAK)
    // One sheet holds sixteen strips of timber, 3 m long each; the bake scripts pick the strip. Roof shingles carry 50 in v.
    vec4 d = texture2D(tDetail, vUv);
    s.normal = bendNormal(n, vW, vUv, unpackXY(d) * 1.05, view);
    float cav = smoothstep(0.1, 0.62, d.b);
    s.albedo = tint * photo(vUv) * mix(0.34, 1.06, cav);
    // Sun and rain bleach what stands open; under eaves and in corners the oak keeps its brown.
    float grey = sat(smoothstep(0.3, 0.95, vC.a) * (0.45 + 0.35 * geo.y) + 0.6 * (mid.r - 0.42));
    s.albedo = mix(s.albedo, dot(s.albedo, vec3(0.3, 0.5, 0.2)) * vec3(1.37, 1.33, 1.25), grey * 0.8);
    // Dust and algae darken what lies flat.
    if (vUv.y < 40.0) s.albedo *= mix(vec3(1.0), vec3(0.62, 0.6, 0.5), smoothstep(0.5, 0.95, geo.y));
    if (vUv.y > 40.0) {
        float moss = smoothstep(0.55, 0.72, mid.g * 0.5 + big.a * 0.5) * smoothstep(0.15, 0.6, d.a);
        s.albedo = mix(s.albedo, vec3(0.075, 0.09, 0.028) * mix(0.6, 1.7, d.a), moss * 0.6);
    }
    s.rough = mix(0.92, 0.78, cav);
#elif defined(RUBBLE)
    // A scanned wall, one tile to 2.5 m. From u = 64 on the same mesh carries slabs and steps of natural rock, and from 128 on trodden cobbles, where no moss lives.
    vec3 skin; vec2 bend;
    if (vUv.x > 50.0) {
        vec4 d = texture2D(tLayer, vUv * 1.15), e = texture2D(tLayer, vUv * 0.33 + 0.7);
        vec3 c = texture2D(tLayerPhoto, vUv * 1.15).rgb;
        skin = c * c * vec3(2.55, 2.55, 2.62) * mix(0.78, 1.16, e.a) * mix(0.7, 1.06, d.b);
        bend = unpackXY(d) * 1.1 + unpackXY(e) * 0.7;
    } else {
        vec4 d = texture2D(tDetail, vUv * 0.4), e = texture2D(tLayer, vUv * 2.6);
        skin = photo(vUv * 0.4) * mix(0.58, 1.08, smoothstep(0.08, 0.55, d.b)) * mix(0.86, 1.12, e.a);
        bend = unpackXY(d) * 1.05 + unpackXY(e) * 0.4;
    }
    s.normal = bendNormal(n, vW, vUv, bend, view);
    s.albedo = tint * skin;
    float grow = smoothstep(0.46, 0.74, mid.g * 0.55 + big.r * 0.45 + 0.24 * geo.y) * smoothstep(-0.1, 0.6, geo.y) * uMoss * (vUv.x > 100.0 ? 0.0 : vUv.x > 50.0 ? 0.4 : 1.0);
    s.albedo = mix(s.albedo, vec3(0.07, 0.095, 0.022) * mix(0.7, 1.7, skin.g * 0.6), grow * 0.7);
    // Dark and glossy at the waterline.
    float wet = smoothstep(0.75, 0.05, vW.y + (mid.r - 0.5) * 0.5) * uWet;
    s.albedo *= mix(1.0, 0.42, wet);
    s.rough = mix(0.9, 0.32, wet);
#elif defined(DAUB)
    // Limewash over clay. v is the height above the splash line; whole hundreds in u say how worn the wall is, 9 being clay that was never washed.
    float worn = floor(vUv.x * 0.01), raw = step(8.5, worn);
    vec2 q = vUv * vec2(0.62, 0.46);
    vec4 l = texture2D(tDetail, q), c = texture2D(tLayer, q);
    float foot = vUv.y + (mid.g - 0.5) * 0.9, splash = smoothstep(0.62, 0.02, foot);
    // The wash falls in the order kept in l.b: first by the ground, where it is splashed and kicked, and in odd patches.
    float bare = max(raw, smoothstep(-0.02, 0.02, 0.15 + 0.085 * worn + 0.3 * splash + 0.36 * (big.r + mid.r - 1.0) - l.b));
    vec3 clay = mix(vec3(0.25, 0.168, 0.096), tint, raw) * photo(q) * mix(0.66, 1.1, c.b);
    vec3 lime = tint * mix(0.84, 1.07, l.a);
    // Rain runs down in a few broad trails, not in stripes.
    float streak = 0.55 * texture2D(tNoise, vec2((vW.x + vW.z) * 0.71, vW.y * 0.05)).g + 0.45 * texture2D(tNoise, vec2((vW.x - vW.z) * 0.23 + 0.4, vW.y * 0.07)).r;
    lime *= mix(0.86, 1.07, mid.b) * mix(0.93, 1.04, texture2D(tNoise, vUv * 0.61).a);
    vec3 stain = mix(vec3(1.0), vec3(0.82, 0.76, 0.66), smoothstep(0.52, 0.7, streak) * 0.6);
    stain *= mix(vec3(1.0), vec3(0.62, 0.5, 0.36), splash * 0.72);
    stain *= mix(vec3(1.0), vec3(0.6, 0.66, 0.4), smoothstep(0.5, 0.0, foot) * smoothstep(0.42, 0.62, big.g) * 0.7);
    s.albedo = mix(lime * stain, clay * mix(vec3(1.0), stain, 0.6), bare);
    s.normal = bendNormal(n, vW, vUv, mix(unpackXY(l) * 0.7, unpackXY(c) * 1.2, bare), view);
    // The broken edge of the wash stands a few millimetres proud.
    vec3 px = dFdx(vW), py = dFdy(vW);
    vec3 lip = dFdx(bare) * px / max(dot(px, px), 1e-9) + dFdy(bare) * py / max(dot(py, py), 1e-9);
    s.normal = normalize(s.normal + lip * min(0.0035, 0.8 / max(length(lip), 1e-3)) * (1.0 - raw));
    s.rough = 0.95; s.spec = 0.03;
#elif defined(THATCH)
    // Scanned straw, 2.5 m across and 1.6 m down the slope. A mirrored second reading takes over in patches, so the tile does not show.
    vec2 q = vUv * vec2(0.4, 0.625) + vec2(0.0, 0.3 * (mid.g - 0.5) + 0.12 * (big.b - 0.5)), q2 = vec2(0.37 - q.x * 0.79, q.y * 0.87 + 0.43);
    float pick = smoothstep(0.46, 0.54, big.r * 0.4 + mid.a * 0.6);
    vec4 d = mix(texture2D(tDetail, q), texture2D(tDetail, q2), pick);
    vec2 bend = unpackXY(d) * vec2(mix(1.0, -1.0, pick), 1.0);
    s.normal = bendNormal(n, vW, vUv, bend * 1.1, view);
    float cav = smoothstep(0.12, 0.7, d.b);
    vec3 straw = tint * mix(photo(q), photo(q2), pick);
    float old = smoothstep(0.36, 0.7, big.r * 0.6 + mid.g * 0.4);
    straw = mix(straw, dot(straw, vec3(0.35, 0.45, 0.2)) * vec3(1.0, 0.93, 0.82), old * 0.6);
    float moss = smoothstep(0.52, 0.72, mid.g * 0.5 + big.a * 0.5 + 0.1 * (d.b - 0.5)) * uMoss * smoothstep(-0.1, 0.4, geo.y);
    straw = mix(straw, vec3(0.095, 0.115, 0.028) * mix(0.6, 1.7, d.b), moss * 0.55);
    s.albedo = straw * mix(0.3, 1.08, cav);
    s.thin = 0.12; s.thinColor = straw;
    s.rough = 0.92; s.spec = 0.03;
#elif defined(CLOTH)
    vec4 d = texture2D(tDetail, vUv * 3.0);
    s.normal = bendNormal(n, vW, vUv, unpackXY(d) * 0.6, view);
#ifdef PHOTO
    s.albedo = tint * photo(vUv * 3.0) * mix(0.7, 1.1, d.b);
#else
    s.albedo = tint * mix(0.75, 1.2, d.a);
#endif
    s.thin = uThin; s.thinColor = tint * tint * 1.6;
    s.rough = 0.95; s.spec = 0.02;
#elif defined(METAL)
    vec4 d = texture2D(tDetail, vUv * 2.0);
    s.normal = bendNormal(n, vW, vUv, unpackXY(d) * 0.5, view);
    s.albedo = tint * mix(0.5, 1.2, d.a);
    s.rough = mix(0.80, 0.56, d.a); s.spec = 0.16;
#elif defined(GLASS)
    // Lead-latticed panes, a little uneven, with firelight behind them after dark.
    vec2 g = vec2(vUv.x + vUv.y, vUv.x - vUv.y) * 7.2;
    vec2 cell = floor(g), q = abs(fract(g) - 0.5);
    float lead = smoothstep(0.42, 0.465, max(q.x, q.y));
    float r = hash12(cell + floor(vC.r * 97.0));
    s.normal = normalize(n + (vec3(r, fract(r * 7.1), fract(r * 13.7)) - 0.5) * 0.14);
    s.albedo = mix(vec3(0.018, 0.022, 0.022) + 0.02 * r, vec3(0.03), lead);
    s.rough = mix(0.12, 0.6, lead); s.spec = mix(0.09, 0.2, lead); s.ao = max(s.ao, 0.6);
    float room = 0.62 + 0.38 * sin(uTime * (2.1 + vC.r * 3.0) + vC.r * 40.0) * sin(uTime * 5.3 + vC.r * 17.0) * 0.4;
    s.emit = vec3(1.0, 0.5, 0.17) * (1.0 - lead) * mix(0.7, 1.2, r) * room * vC.g * uLamps * 3.4;
    if (vC.b > 0.5) {
        // An opening without glass. The room behind it is worked out from the line of sight: floor, walls, beams, and a hearth in its middle.
        // uv is the place on the wall in metres, with v = 0 at the foot of the house; floors lie 2.75 m apart.
        vec3 along = normalize(cross(vec3(0.0, 1.0, 0.0), geo));
        vec3 rd = vec3(-dot(view, along), -view.y, max(dot(view, geo), 0.03));
        float deck = floor((vUv.y - 0.3) / 2.75) * 2.75 + 0.3, cell = floor(vUv.x / 3.6) * 3.6;
        vec3 a = vec3(((rd.x > 0.0 ? cell + 3.6 : cell) - vUv.x) / rd.x, ((rd.y > 0.0 ? deck + 2.4 : deck) - vUv.y) / rd.y, 3.4 / rd.z);
        float t = min(a.x, min(a.y, a.z));
        vec3 hit = vec3(vUv, 0.0) + rd * t;
        vec4 grime = texture2D(tNoise, hit.xy * 0.23 + hit.zy * 0.31);
        vec3 skin = vec3(0.24, 0.18, 0.115) * (0.25 + 1.5 * grime.g * grime.g + 0.35 * grime.r);
        if (t == a.y) skin = rd.y < 0.0 ? vec3(0.21, 0.155, 0.1) * (0.6 + 0.8 * grime.r) : vec3(0.09, 0.066, 0.045) * (0.5 + step(0.35, fract(hit.x * 1.6)));
        else skin *= mix(0.3, 1.0, smoothstep(0.07, 0.09, abs(fract((hit.x + hit.z) * 0.62) - 0.5)));
        // Daylight comes in by the opening and thins with distance; after dark the fire on the floor takes over.
        float day = (t == a.x ? 0.3 : 1.0) / (1.0 + 0.55 * t * t), d2 = dot(hit - vec3(cell + 1.8, deck + 0.2, 2.1), hit - vec3(cell + 1.8, deck + 0.2, 2.1));
        s.normal = n; s.albedo = vec3(0.002); s.spec = 0.0; s.rough = 1.0;
        s.emit = skin / PI * (skyLight(geo) * day * 0.75 + vec3(1.0, 0.44, 0.13) * room * vC.g * (uLamps * 30.0 + 1.1) / (0.6 + d2 * 1.5));
    }
#elif defined(POOL)
    // Still water in a vessel: dark to look into, a mirror when seen flat, trembling a little.
    vec4 t1 = texture2D(tNoise, vW.xz * 1.9 + uTime * vec2(0.023, 0.017)), t2 = texture2D(tNoise, vW.zx * 3.3 - uTime * vec2(0.019, 0.027));
    s.normal = normalize(n + vec3(t1.r + t2.g - 1.0, 0.0, t1.g + t2.r - 1.0) * 0.09);
    s.albedo = tint * (0.7 + 0.6 * t1.b);
    s.rough = 0.05; s.spec = 0.03; s.ao = max(s.ao, 0.75);
#elif defined(GLOW)
    float fl = 0.75 + 0.25 * sin(uTime * 11.0 + vW.x * 3.0) * sin(uTime * 7.3 + vW.z * 5.0);
    float n2 = texture2D(tNoise, vUv * 1.7 + vec2(uTime * 0.03, uTime * 0.021)).g;
    s.albedo = vec3(0.02);
    s.emit = tint * fl * smoothstep(0.25, 0.85, n2 + 0.2) * uGlowPower;
#elif defined(LAMP)
    s.albedo = tint * 0.25;
    s.emit = tint * (0.86 + 0.14 * sin(uTime * 9.0 + vW.x * 7.0) * sin(uTime * 6.1 + vW.z * 5.0)) * uGlowPower * uLamps;
#else
    vec4 d = texture2D(tDetail, vUv * 1.6);
    s.normal = bendNormal(n, vW, vUv, unpackXY(d) * uBump, view);
    s.albedo = tint * mix(0.75, 1.2, d.a);
    s.rough = uRough;
#endif
#if defined(OAK) || defined(RUBBLE) || defined(DAUB) || defined(THATCH)
    // Light deep in a building has bounced off wood, straw and earth, so it has lost its blue.
    vec3 warm = mix(vec3(1.32, 1.02, 0.66), vec3(1.0), smoothstep(0.1, 0.85, s.ao)) * mix(vec3(1.0), vec3(1.24, 1.0, 0.66), sat(geo.y));
    s.emit += s.albedo / PI * skyLight(s.normal) * s.ao * (warm - 1.0);
#endif
    float sh = getShadowMask();
    gl_FragColor = vec4(lightSurface(s, vW, view, sh, viewMatrix), 1.0);
}
