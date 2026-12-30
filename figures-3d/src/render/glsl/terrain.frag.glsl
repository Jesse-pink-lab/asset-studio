// The ground. Maps say what each spot is (textures/ground, lanes and floor .png.ts); scanned surfaces give it its grain.
uniform sampler2D tTurf;
uniform sampler2D tEarth;
uniform sampler2D tSward;
uniform sampler2D tMud;
uniform sampler2D tPebble;
uniform sampler2D tGravel;
uniform sampler2D tLitter;
uniform sampler2D tRock;
uniform sampler2D tGround;
uniform sampler2D tLanes;
uniform sampler2D tFloor;
uniform sampler2D tRipple;
uniform vec4 uPlough[2];
uniform vec2 uKeep; // the castle, whose hill stays open
uniform float uClipY;
varying vec3 vW;
varying vec3 vN;
varying vec3 vC;

vec2 turn(vec2 p) { return vec2(p.x * 0.8 - p.y * 0.6, p.x * 0.6 + p.y * 0.8); }
// One surface at two unrelated scales, so its repeat never shows.
vec4 twice(sampler2D t, vec2 p, float s, out vec2 xy) {
    vec4 a = texture2D(t, p * s), b = texture2D(t, turn(p) * s * 0.271 + 0.37);
    vec2 q = b.xy * 2.0 - 1.0;
    xy = (a.xy * 2.0 - 1.0) + vec2(q.x * 0.8 + q.y * 0.6, q.y * 0.8 - q.x * 0.6) * 0.6;
    return vec4(0.0, 0.0, a.b * 0.7 + b.b * 0.3, a.a * 0.62 + b.a * 0.38);
}
void main() {
    if (vW.y < uClipY) discard;
    vec3 view = normalize(cameraPosition - vW), n = normalize(vN);
    vec2 w = vW.xz;
    float dist = distance(cameraPosition, vW);
    vec4 big = texture2D(tNoise, w * 0.0093), mid = texture2D(tNoise, w * 0.061 + 0.4), fine = texture2D(tNoise, w * 0.31);
    vec2 g = w / 256.0 + 0.5, wob = (fine.rg - 0.5) * 0.0022;
    float core = step(max(abs(w.x), abs(w.y)), 127.5), forest = smoothstep(0.18, 0.62, vC.r + (mid.r - 0.5) * 0.25);
    vec4 m = mix(vec4(0.0, 0.0, 0.0, 1.0), texture2D(tGround, g + wob), core), lane = texture2D(tLanes, g), lies = texture2D(tFloor, g + wob) * core;
    // Thin grass that is neither path, bank nor field means a house stands close.
    float cover = smoothstep(0.95, 0.35, m.a) * (1.0 - smoothstep(0.02, 0.2, m.r + m.g + m.b)) * core;

    vec2 xt, xe, xm, xp, xg;
    vec4 turf = twice(tSward, w, 0.62, xt), earth = twice(tEarth, w, 0.42, xe), mud = twice(tMud, w, 0.55, xm), peb = twice(tPebble, w, 0.52, xp), stones = twice(tGravel, w, 0.5, xg);

    // Grass seen between its blades: greener in hollows, straw-coloured where it is dry.
    float dry = smoothstep(0.35, 0.78, big.r * 0.6 + mid.r * 0.4);
    float straws = smoothstep(0.5, 0.85, turf.a + (fine.b - 0.5) * 0.5);
    vec3 cTurf = mix(vec3(0.036, 0.046, 0.017), mix(mix(vec3(0.122, 0.155, 0.05), vec3(0.186, 0.174, 0.072), dry), vec3(0.28, 0.235, 0.123), straws * (0.35 + 0.4 * dry)), smoothstep(0.05, 0.75, turf.a));
    // Trodden earth: pale and dusty where it is dry, browner in the hollows, darker where many feet have ground it in.
    float dust = smoothstep(0.28, 0.72, mid.g * 0.55 + big.g * 0.3 + fine.g * 0.25), ground_in = smoothstep(0.4, 0.75, texture2D(tNoise, w * 0.13 + 0.21).r);
    vec3 cEarth = mix(vec3(0.094, 0.063, 0.038), mix(vec3(0.216, 0.153, 0.094), vec3(0.274, 0.21, 0.138), dust), smoothstep(-0.1, 0.8, earth.a)) * mix(1.0, 0.7, ground_in) * mix(0.9, 1.08, big.r);
    vec3 cMud = mix(vec3(0.03, 0.022, 0.015), vec3(0.118, 0.088, 0.061), mud.a) * mix(0.85, 1.15, mid.g);
    vec3 cPeb = mix(vec3(0.085, 0.07, 0.05), vec3(0.36, 0.305, 0.225), peb.a);
    vec3 cSoil = mix(vec3(0.036, 0.024, 0.015), vec3(0.125, 0.086, 0.055), mud.a);

    float wEarth = smoothstep(0.32, 0.58, m.r + (earth.b - turf.b) * 0.4 + (fine.r - 0.5) * 0.34);
    float wPeb = smoothstep(0.35, 0.62, m.g + (peb.b - turf.b) * 0.3 + (mid.r - 0.5) * 0.3);
    float wSoil = smoothstep(0.35, 0.6, m.b + (fine.r - 0.5) * 0.25);

    vec3 c = cTurf;
    vec2 xy = xt * 0.75;
    float hh = turf.b, rough = 0.95, spec = 0.025;
    // Beside a path and round the houses the turf is trampled thin and the earth shows through.
    float thin = max(smoothstep(0.03, 0.38, m.r) * 0.7, cover);
    float bare = smoothstep(0.38, 0.68, thin + (fine.g - 0.5) * 0.5 - turf.b * 0.25 + earth.b * 0.2);
    c = mix(c, cEarth * 0.82, bare);
    xy = mix(xy, xe * 0.8, bare);
    hh = mix(hh, earth.b, bare);

    // Fallen leaves: a brown carpet in the woods, thinner under single trees, blown off the paths.
    float under = max(lies.r, forest * 0.92) * mix(1.0, 0.72, smoothstep(70.0, 220.0, dist));
    if (under > 0.02) {
        vec4 leaf = texture2D(tLitter, w * 0.5), leaf2 = texture2D(tLitter, turn(w) * 0.31 + 0.2);
        float wLeaf = smoothstep(0.42, 0.66, under * (1.0 - 0.75 * wEarth) + (leaf.b - 0.5) * 0.35 + (fine.r - 0.5) * 0.4 + (mid.b - 0.5) * 0.3);
        float shade = mix(leaf.a, leaf2.a, smoothstep(0.42, 0.58, fine.b));
        vec3 cLeaf = mix(vec3(0.026, 0.019, 0.012), mix(vec3(0.27, 0.175, 0.092), vec3(0.21, 0.185, 0.09), smoothstep(0.35, 0.65, texture2D(tNoise, w * 1.7).g)), shade);
        c = mix(c, cLeaf, wLeaf);
        xy = mix(xy, (leaf.xy * 2.0 - 1.0) * 0.8 + (leaf2.xy * 2.0 - 1.0) * 0.4, wLeaf);
        hh = mix(hh, leaf.b, wLeaf);
    }
    float soilRow = 0.0;
    if (wSoil > 0.0) {
        for (int i = 0; i < 2; i++) {
            vec2 q = w - uPlough[i].xy;
            float s = q.x * sin(uPlough[i].z) + q.y * cos(uPlough[i].z);
            if (length(q) < uPlough[i].w) soilRow = sin(s * 8.4 + mid.r * 2.0 + fine.r * 0.8);
        }
        c = mix(c, cSoil * (0.8 + 0.35 * soilRow), wSoil);
        xy = mix(xy, xm * 1.2, wSoil);
        hh = mix(hh, mud.b, wSoil);
    }

    // Where the corn has been cut: pale stubble in rows and trodden straw.
    float reaped = core > 0.5 && dist < 220.0 ? mown(w + (fine.rg - 0.5) * 0.12) : 0.0;
    if (reaped > 0.0) {
        float along = (w.x - uField.x) * uField.z - (w.y - uField.y) * uField.w, row = 0.5 + 0.5 * sin(along * 36.0 + fine.g * 2.0);
        c = mix(c, mix(vec3(0.15, 0.108, 0.058), vec3(0.45, 0.345, 0.165), clamp(0.55 * straws + 0.45 * fine.r + 0.35 * row, 0.0, 1.0)), 0.9 * reaped);
        hh = mix(hh, 0.45 + 0.4 * fine.r, reaped);
    }

    // Two wheel tracks a cart's width apart, wandering, with a fainter older pair beside them.
    float off = (lane.r - 0.5) * 6.0 + (mid.r - 0.5) * 0.6 + (fine.g - 0.5) * 0.16, s1 = abs(off) - 0.72, s2 = abs(off + 0.36) - 0.72;
    float r1 = exp(-s1 * s1 * 62.0), r2 = 0.62 * smoothstep(0.38, 0.6, mid.b) * exp(-s2 * s2 * 70.0), rut = lies.a * max(r1, r2) * core;
    vec2 across = (lane.gb * 2.0 - 1.0) * lies.a * core * (r1 > r2 ? s1 * r1 * sign(off) : s2 * r2 * sign(off + 0.36)) * 7.5;
    float damp = clamp(rut * 0.62 + lies.b * 0.95, 0.0, 1.0), wMud = wEarth * smoothstep(0.24, 0.6, rut * 0.6 + lies.b * 0.8 + (fine.b - 0.5) * 0.35);
    c = mix(c, cEarth * mix(1.0, 0.62, damp), wEarth);
    // Feet polish the middle of a path; its rim stays rough.
    xy = mix(xy, xe * mix(1.1, 0.55, smoothstep(0.7, 1.0, m.r)), wEarth);
    hh = mix(hh, earth.b, wEarth);
    c = mix(c, cMud, wMud);
    xy = mix(xy, xm * 1.15, wMud);
    hh = mix(hh, mud.b, wMud);
    xy -= across * wEarth;

    // Small stones work loose and gather at the edges.
    float wStone = smoothstep(0.34, 0.6, lane.a * core * 0.85 + stones.a * 0.55 - 0.3) * (1.0 - 0.6 * rut);
    c = mix(c, mix(vec3(0.05, 0.038, 0.027), mix(vec3(0.42, 0.375, 0.31), vec3(0.34, 0.3, 0.27), fine.r), stones.a), wStone * 0.9);
    xy = mix(xy, xg * 1.2, wStone);
    hh = mix(hh, 0.35 + 0.65 * stones.b, wStone);
    // Straw: the blade pattern of the turf again, dry and trodden flat.
    if (lies.g > 0.02) {
        vec4 st = texture2D(tTurf, turn(w) * 0.94 + 0.2);
        float wStraw = smoothstep(0.5, 0.72, st.b * 0.62 + lies.g * 0.62 + (fine.b - 0.5) * 0.3) * (1.0 - 0.5 * damp);
        c = mix(c, vec3(0.4, 0.305, 0.15) * mix(0.42, 1.45, st.a), wStraw * 0.92);
        xy = mix(xy, (st.xy * 2.0 - 1.0) * 0.8, wStraw);
        hh = mix(hh, st.b, wStraw);
    }

    // Bare rock on steep ground, looked at from three sides so it never smears.
    float steep = smoothstep(0.84, 0.64, n.y + (mid.r - 0.5) * 0.22 + (fine.r - 0.5) * 0.1) * (1.0 - wEarth);
    vec3 rockBump = vec3(0.0);
    if (steep > 0.0) {
        vec3 k = pow(abs(n), vec3(4.0));
        k /= k.x + k.y + k.z;
        vec4 a = texture2D(tRock, vW.zy * 0.13), b = texture2D(tRock, w * 0.13), d = texture2D(tRock, vW.xy * 0.13), a2 = texture2D(tRock, vW.zy * vec2(0.021, 0.034)), d2 = texture2D(tRock, vW.xy * vec2(0.021, 0.034));
        vec3 qa = (a.xyz * 2.0 - 1.0) + (a2.xyz * 2.0 - 1.0) * 2.2, qd = (d.xyz * 2.0 - 1.0) + (d2.xyz * 2.0 - 1.0) * 2.2, qb = b.xyz * 2.0 - 1.0;
        rockBump = (vec3(0.0, qa.y, qa.x) * k.x + vec3(qb.x, 0.0, qb.y) * k.y + vec3(qd.x, qd.y, 0.0) * k.z) * steep * 1.2;
        float tone = dot(vec3(a.a * 0.4 + a2.a * 0.6, b.a, d.a * 0.4 + d2.a * 0.6), k), deep = dot(vec3(a.b * 0.4 + a2.b * 0.6, b.b, d.b * 0.4 + d2.b * 0.6), k);
        // Beds of paler and darker stone, tilted a little.
        float beds = texture2D(tNoise, vec2(vW.y * 0.055 + (vW.x + vW.z) * 0.006, 0.3)).r;
        vec3 cRock = mix(vec3(0.07, 0.066, 0.058), vec3(0.36, 0.335, 0.29), tone * 0.8 + 0.3 * (beds - 0.35));
        // Grass and moss hold on to ledges.
        cRock = mix(cRock, vec3(0.075, 0.092, 0.03), smoothstep(0.5, 0.72, n.y * 0.5 + mid.g * 0.35 + deep * 0.28) * 0.85);
        // The gorge upstream is damp and overgrown.
        cRock = mix(cRock, vec3(0.036, 0.043, 0.02) * (0.6 + 0.9 * tone), smoothstep(46.0, 14.0, vW.y) * smoothstep(140.0, 175.0, length(w)) * 0.8);
        c = mix(c, cRock, steep);
        xy *= 1.0 - steep;
        hh = mix(hh, deep, steep);
    }
    c = mix(c, cPeb, wPeb); xy = mix(xy, xp * 1.1, wPeb); hh = mix(hh, peb.b, wPeb);

    // Distant farmland: strips of crop between dark hedges.
    float away = smoothstep(135.0, 175.0, max(abs(w.x), abs(w.y))) * (1.0 - smoothstep(0.02, 0.3, vC.r)) * smoothstep(0.93, 0.975, n.y) * smoothstep(75.0, 45.0, vW.y);
    if (away > 0.0) {
        float a = 0.35 + 0.5 * floor(big.a * 3.0);
        vec2 q = mat2(cos(a), -sin(a), sin(a), cos(a)) * (w + (mid.rg - 0.5) * 9.0);
        vec2 cell = q / vec2(74.0, 31.0);
        vec2 id = floor(cell), f = abs(fract(cell) - 0.5) * vec2(74.0, 31.0);
        float r = hash12(id + a);
        vec3 crop = r < 0.3 ? vec3(0.2, 0.15, 0.055) : r < 0.5 ? vec3(0.1, 0.076, 0.048) : r < 0.75 ? vec3(0.062, 0.088, 0.026) : vec3(0.108, 0.114, 0.04);
        crop *= 0.86 + 0.28 * sin(q.y * 2.4) * smoothstep(420.0, 160.0, dist) + 0.25 * (fine.r - 0.5);
        float hedge = smoothstep(35.4, 36.4, f.x) + smoothstep(14.0, 14.9, f.y);
        c = mix(c, mix(crop, vec3(0.02, 0.032, 0.012), sat(hedge)), away);
    }
    // Past the shadow maps the floor of a wood is simply dark.
    float gloom = smoothstep(0.3, 0.75, vC.r) * smoothstep(100.0, 165.0, dist) * smoothstep(1050.0, 1000.0, length(w)) * smoothstep(150.0, 105.0, vW.y + (big.r - 0.5) * 60.0) * smoothstep(0.55, 0.75, n.y) * smoothstep(95.0, 150.0, distance(w, uKeep));
    c = mix(c, vec3(0.022, 0.026, 0.013) * (0.7 + 0.6 * mid.r), gloom);
    // Mountains: gullies and strata from slow samples of the noise, woods below, snow above.
    float remote = smoothstep(240.0, 420.0, dist);
    if (remote > 0.0) {
        // Ridged noise sampled at three points gives gullies that catch the light.
        vec2 q = w * 0.0019; float e = 0.006;
        float h0 = texture2D(tNoise, q).a + 0.45 * texture2D(tNoise, q * 3.7).a;
        float hx = texture2D(tNoise, q + vec2(e, 0.0)).a + 0.45 * texture2D(tNoise, (q + vec2(e, 0.0)) * 3.7).a;
        float hz = texture2D(tNoise, q + vec2(0.0, e)).a + 0.45 * texture2D(tNoise, (q + vec2(0.0, e)) * 3.7).a;
        n = normalize(n + vec3(h0 - hx, 0.0, h0 - hz) * 5.2 * remote * smoothstep(20.0, 90.0, vW.y));
        vec4 r2 = texture2D(tNoise, w.yx * 0.021 + 0.3), crowns = texture2D(tNoise, turn(w) * 0.085), tips = texture2D(tNoise, w * 0.19 + 0.6);
        float level = vW.y + (big.r - 0.5) * 60.0 + (h0 - 0.8) * 60.0;
        vec3 scree = mix(vec3(0.07, 0.068, 0.064), vec3(0.21, 0.2, 0.18), r2.r * 0.6 + r2.b * 0.4);
        vec3 alp = mix(vec3(0.058, 0.068, 0.03), scree, smoothstep(125.0, 185.0, level));
        // Dark spruce climbs the lower slopes in tongues, leaving meadows and rock between them.
        float line = smoothstep(188.0, 132.0, level + 40.0 * (1.0 - vN.y) + 44.0 * (r2.g - 0.5)), stand = line * smoothstep(0.4, 0.58, r2.a * 0.55 + big.b * 0.6);
        vec3 pine = mix(vec3(0.017, 0.028, 0.02), vec3(0.05, 0.07, 0.042), smoothstep(0.25, 0.8, crowns.g * 0.55 + tips.r * 0.5));
        alp = mix(alp, pine, stand);
        float snow = smoothstep(168.0, 228.0, level + 46.0 * (n.y - 0.8)) * smoothstep(0.42, 0.74, n.y);
        alp = mix(alp, vec3(0.74, 0.77, 0.82), snow);
        c = mix(c, alp, remote * smoothstep(26.0, 52.0, vW.y) * (1.0 - gloom));
        n = normalize(n + vec3(crowns.r - 0.5, 0.0, tips.g - 0.5) * 1.3 * stand * remote);
        hh = mix(hh, 0.35 + 0.5 * h0, remote);
    }

    // Damp margins, then the river bed.
    float depth = -vW.y, wetBank = max(smoothstep(0.42, -0.02, vW.y + (fine.r - 0.5) * 0.16) * core, 0.0);
    c *= mix(1.0, 0.45, wetBank);
    rough = mix(rough, 0.42, wetBank * step(0.0, vW.y));
    spec = mix(spec, 0.05, wetBank);
    float below = smoothstep(0.0, 0.12, depth) * core;
    c = mix(c, c * vec3(0.95, 0.95, 0.72) + vec3(0.006, 0.009, 0.001), below);
    // Wet mud shines a little, and water stands in the deepest marks.
    float slick = wMud * smoothstep(0.35, 0.85, damp), level = lies.b * 0.82 + rut * 0.3 + (mid.a - 0.5) * 0.22 - mud.b * 0.3;
    float pool = smoothstep(0.52, 0.56, level) * wEarth * step(0.5, m.r) * smoothstep(95.0, 60.0, dist);
    rough = mix(rough, 0.5, slick);
    spec = mix(spec, 0.045, slick);
    c *= mix(1.0, 0.42, pool);

    Surface s;
    float soft = smoothstep(160.0, 20.0, dist) * (1.0 - 0.97 * pool);
    s.normal = normalize(vec3(n.x + xy.x * soft, n.y, n.z + xy.y * soft) + rockBump * mix(0.75, 1.0, smoothstep(420.0, 60.0, dist)));
    s.albedo = c * mix(0.62, 1.0, max(smoothstep(0.05, 0.6, hh), pool));
    s.rough = rough; s.spec = spec; s.thin = 0.0; s.thinColor = vec3(0.0);
    // Light that sunlit ground and leaves around throw back into the shade.
    s.emit = s.albedo / PI * uSunColor * vec3(0.115, 0.093, 0.05) * sat(uSunDir.y * 5.0 + 0.1) * sat(dot(uSunColor, vec3(0.2)));
    s.ao = mix(0.72, 1.0, max(smoothstep(0.1, 0.65, hh), pool)) * mix(1.0, 0.72, cover * cover) * (1.0 - 0.4 * gloom);
    float sh = getShadowMask() * (1.0 - 0.7 * gloom);
    if (below > 0.0) {
        vec2 q = w * 0.42 + vec2(uTime * 0.05, uTime * 0.03);
        float a = texture2D(tRipple, q).a, b = texture2D(tRipple, w.yx * 0.37 - vec2(uTime * 0.041, uTime * 0.06)).a;
        s.emit += s.albedo * uSunColor * sh * pow(sat(min(a, b) * 1.6), 2.0) * 1.5 * below * exp(-depth * 1.1);
    }
    vec3 lit = lightSurface(s, vW, view, sh, viewMatrix);
    if (pool > 0.0) {
        vec2 q = (texture2D(tRipple, w * 0.35 + uTime * 0.012).xy * 2.0 - 1.0) * 0.02;
        vec3 up = normalize(vec3(q.x, 1.0, q.y));
        float f = 0.03 + 0.97 * pow(1.0 - sat(dot(up, view)), 5.0);
        lit = mix(lit, lit * (1.0 - f) + skyMirror(reflect(-view, up)) / PI * f + uSunColor * sh * ggx(up, view, uSunDir, 0.09) * 0.03, pool);
    }
    gl_FragColor = vec4(lit, 1.0);
}
