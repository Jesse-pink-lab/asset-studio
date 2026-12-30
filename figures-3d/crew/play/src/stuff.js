// What he is made of: cloth with a real weave, skin that lets light in, eyes with a cornea, hair, brass, plastic.
import * as THREE from 'three';

// ---------------------------------------------------------------- shared pieces of shader
const WEAVE_V = /* glsl */`attribute vec2 weave; varying vec2 vWeave;`;
const WEAVE_F = /* glsl */`
varying vec2 vWeave;
// A relief that repeats, laid over a surface along its own two directions; far away it fades by itself, because its small pictures are flat.
vec3 onto(vec3 N, vec2 at, vec2 n){
  vec3 a = dFdx(-vViewPosition), b = dFdy(-vViewPosition); vec2 u = dFdx(at), v = dFdy(at); vec3 p = cross(b, N), q = cross(N, a);
  vec3 T = p * u.x + q * v.x, B = p * u.y + q * v.y; float k = max(dot(T, T), dot(B, B)); if (k < 1e-24) return N; k = inversesqrt(k);
  return normalize(T * k * n.x + B * k * n.y + N);
}`;
// Three knows no half shadow inside a hollow for the sun; a deep hollow also dims the direct light a little.
const HOLLOW = /* glsl */`
#ifdef USE_AOMAP
  { float ao = texture2D(aoMap, vAoMapUv).r; reflectedLight.directDiffuse *= mix(1.0, smoothstep(0.0, .55, ao), .55); reflectedLight.directSpecular *= smoothstep(.05, .6, ao); }
#endif`;
const patch = (m, key, fn) => { m.onBeforeCompile = s => { fn(s); m.userData.shader = s }; m.customProgramCacheKey = () => key; return m };
/** Single glaring points would survive the smoothing of edges as white specks: no point may be brighter than this. */
const calm = (f, most) => swap(f, '#include <opaque_fragment>', `#include <opaque_fragment>\n gl_FragColor.rgb = min(gl_FragColor.rgb, vec3(${most.toFixed(2)}));`);
const swap = (s, a, b) => { if (!s.includes(a)) throw new Error('shader piece not found: ' + a.slice(0, 60)); return s.replace(a, b) };

// A bent sleeve lies tight over the elbow: skinning alone leaves it there as a round lump. The cloth on the outer side is drawn in toward the arm, the more the further he bends it.
const ELBOW = /* glsl */`uniform vec3 elbowAt[2], elbowAxis[2]; uniform vec4 elbowOut[2];
vec3 drawn(vec3 p){ for (int i = 0; i < 2; i++) { if (elbowOut[i].w < .002) continue; vec3 q = p - elbowAt[i]; float s = dot(q, elbowAxis[i]); if (abs(s) > .17) continue; vec3 r = q - elbowAxis[i] * s; float l = length(r); if (l > .14 || l < 1e-4) continue;
  float w = exp(-s * s / .0044) * smoothstep(-.25, .80, dot(r / l, elbowOut[i].xyz)) * elbowOut[i].w; p -= r * min(.42, .027 / l) * w; } return p; }`;
/** The same for the shadow he throws. */
export function elbowShadow(E) { const m = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking }); m.onBeforeCompile = s => { Object.assign(s.uniforms, E); s.vertexShader = swap(swap(s.vertexShader, '#include <common>', '#include <common>\n' + ELBOW), '#include <begin_vertex>', '#include <begin_vertex>\n transformed = drawn(transformed);') }; m.customProgramCacheKey = () => 'elbowShadow'; return m }
/** Cloth. tiles: up to three weaves [{map, size (metres of one repeat), relief, shade}] chosen by the mark in the blue channel of the orm picture (0, .5, 1), or the first one alone. */
export function cloth({ elbows = null, base, normal, orm, tiles, vertex = false, rough = .85, sheen = 0, sheenColor = 0xffffff, sheenRough = .5, key, metal = 0, tint = 0xffffff, normalScale = 1, fuzz = 0, gloss = 1 }) {
  const m = new THREE.MeshPhysicalMaterial({ specularIntensity: gloss, map: base || null, normalMap: normal || null, aoMap: orm || null, roughnessMap: orm || null, roughness: orm ? 1 : rough, metalness: metal, color: tint, vertexColors: vertex, sheen, sheenColor: new THREE.Color(sheenColor), sheenRoughness: sheenRough, envMapIntensity: 1 });
  if (normal) m.normalScale.set(normalScale, normalScale);
  const n = tiles.length; const U = { fuzz: { value: fuzz } }; tiles.forEach((t, i) => { U['t' + i] = { value: t.map }; U['s' + i] = { value: new THREE.Vector4(1 / t.size, t.relief ?? 1, t.shade ?? 1, t.rough ?? 0) } });
  return patch(m, 'cloth' + key + n + !!orm + vertex + (fuzz > 0), s => {
    Object.assign(s.uniforms, U, elbows || {});
    s.vertexShader = swap(swap(s.vertexShader, '#include <common>', '#include <common>\n' + WEAVE_V + (elbows ? ELBOW : '')), '#include <begin_vertex>', '#include <begin_vertex>\n vWeave = weave;' + (elbows ? ' transformed = drawn(transformed);' : ''));
    let f = swap(s.fragmentShader, '#include <common>', '#include <common>\n' + WEAVE_F + tiles.map((t, i) => `uniform sampler2D t${i}; uniform vec4 s${i};`).join('\n') + '\nuniform float fuzz; vec3 weaveN; float weaveS;');
    if (vertex) f = swap(f, '#include <color_fragment>', 'diffuseColor.rgb *= vColor.rgb * vColor.rgb;');
    const read = i => `(vec3(texture2D(t${i}, vWeave * s${i}.x).rgb))`;
    const pick = n === 1 ? `vec3 w0 = ${read(0)}; weaveN = vec3((w0.xy * 2.0 - 1.0) * s0.y, 0.0); weaveS = mix(1.0, w0.z * 2.0, s0.z);`
      : `float mark = texture2D(aoMap, vAoMapUv).b; vec3 w0 = ${read(0)}, w1 = ${read(1)}${n > 2 ? `, w2 = ${read(2)}` : ''}; vec3 a0 = vec3((w0.xy * 2.0 - 1.0) * s0.y, mix(1.0, w0.z * 2.0, s0.z)), a1 = vec3((w1.xy * 2.0 - 1.0) * s1.y, mix(1.0, w1.z * 2.0, s1.z))${n > 2 ? `, a2 = vec3((w2.xy * 2.0 - 1.0) * s2.y, mix(1.0, w2.z * 2.0, s2.z))` : ''}; vec3 a = ${n > 2 ? 'mark < .5 ? mix(a0, a1, smoothstep(.15, .35, mark)) : mix(a1, a2, smoothstep(.65, .85, mark))' : 'mix(a0, a1, smoothstep(.35, .65, mark))'}; weaveN = vec3(a.xy, 0.0); weaveS = a.z;`;
    f = swap(f, '#include <map_fragment>', '#include <map_fragment>\n' + pick + '\n diffuseColor.rgb *= weaveS;');
    f = swap(f, '#include <normal_fragment_maps>', '#include <normal_fragment_maps>\n normal = onto(normal, vWeave, weaveN.xy);');
    if (fuzz > 0) f = swap(f, '#include <lights_fragment_end>', `#include <lights_fragment_end>
      { // loose fibres stand off the cloth and catch the light at its edge
        float edge = pow(1.0 - saturate(dot(geometryNormal, geometryViewDir)), 3.0);
        #if NUM_DIR_LIGHTS > 0
          float back = pow(saturate(dot(-directionalLights[0].direction, geometryViewDir)), 3.0), side = saturate(dot(normalize(vNormal), directionalLights[0].direction) * .75 + .25);
          float lit = 1.0;
          #if defined(USE_SHADOWMAP) && NUM_DIR_LIGHT_SHADOWS > 0
            lit = receiveShadow ? getShadow(directionalShadowMap[0], directionalLightShadows[0].shadowMapSize, directionalLightShadows[0].shadowIntensity, directionalLightShadows[0].shadowBias, directionalLightShadows[0].shadowRadius, vDirectionalShadowCoord[0]) : 1.0;
          #endif
          reflectedLight.directDiffuse += directionalLights[0].color * diffuseColor.rgb * edge * fuzz * (.10 + 1.1 * back) * side * lit;
        #endif
        reflectedLight.indirectDiffuse *= 1.0 + edge * fuzz * .35;
      }`);
    s.fragmentShader = swap(f, '#include <aomap_fragment>', '#include <aomap_fragment>\n' + HOLLOW);
  });
}

/** Skin: the light goes in and comes out a little further on, red furthest; ears let the sun through. */
export function skin({ base, pores, key = '', poreScale = 18, vertex = true, rough = .60, creases = null }) {
  const m = new THREE.MeshPhysicalMaterial({ map: base, roughness: rough, metalness: 0, vertexColors: false, specularIntensity: .46, sheen: .16, sheenRoughness: .45, sheenColor: new THREE.Color(.9, .75, .62) });
  if (creases) m.userData.crease = { value: .2 }; const lined = f => !creases ? f : swap(swap(swap(f, 'uniform sampler2D pores;', 'uniform sampler2D pores, creases; uniform float crease; vec3 lines;'), 'poreN = vec3(p.xy * 2.0 - 1.0, 0.0);', 'poreN = vec3(p.xy * 2.0 - 1.0, 0.0); lines = texture2D(creases, vMapUv).rgb; diffuseColor.rgb *= mix(vec3(1.0), vec3(.70, .55, .49), lines.z * crease);'), 'normal = onto(normal, vMapUv * poreScale, poreN.xy * 1.25);', 'normal = onto(normal, vMapUv * poreScale, poreN.xy * 1.25); normal = onto(normal, vMapUv, (lines.xy * 2.0 - 1.0) * crease * 1.3);');      // lines of a smile
  return patch(m, 'skin' + key + vertex, s => {
    if (creases) Object.assign(s.uniforms, { creases: { value: creases }, crease: m.userData.crease });
    Object.assign(s.uniforms, { pores: { value: pores }, poreScale: { value: poreScale }, wrap: { value: new THREE.Vector3(.20, .125, .085) }, through: { value: new THREE.Color(1.0, .20, .055) } });
    s.vertexShader = swap(swap(s.vertexShader, '#include <common>', '#include <common>\n attribute vec4 deep; varying vec4 vDeep;'), '#include <begin_vertex>', '#include <begin_vertex>\n vDeep = deep;');
    let f = swap(s.fragmentShader, '#include <common>', '#include <common>\n uniform sampler2D pores; uniform float poreScale; uniform vec3 wrap, through; varying vec4 vDeep; vec3 poreN;' + WEAVE_F.replace('varying vec2 vWeave;', ''));
    f = swap(f, '#include <map_fragment>', `#include <map_fragment>
      { vec3 p = texture2D(pores, vMapUv * poreScale).rgb; poreN = vec3(p.xy * 2.0 - 1.0, 0.0); diffuseColor.rgb *= mix(1.0, p.z * 2.0, .8); diffuseColor.rgb *= vDeep.rgb * vDeep.rgb; }`);
    f = swap(f, '#include <roughnessmap_fragment>', `#include <roughnessmap_fragment>
      { float l = dot(diffuseColor.rgb, vec3(.3, .59, .11)); roughnessFactor = clamp(roughnessFactor + (.13 - l) * .7, .44, .78); }`);      // stubble, brows and the shaved scalp shine less than the bare forehead
    f = swap(f, '#include <normal_fragment_maps>', '#include <normal_fragment_maps>\n normal = onto(normal, vMapUv * poreScale, poreN.xy * 1.25);');
    f = swap(f, '#include <lights_physical_pars_fragment>', `#include <lights_physical_pars_fragment>
      vec3 softTurn(float nl){ vec3 w = wrap; vec3 d = clamp((vec3(nl) + w) / (1.0 + w), 0.0, 1.0); return d * d * (3.0 - 2.0 * d) * .35 + d * .65; }
      void RE_Direct_Skin(const in IncidentLight directLight, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in PhysicalMaterial material, inout ReflectedLight reflectedLight){
        vec3 was = reflectedLight.directDiffuse; RE_Direct_Physical(directLight, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight);
        float nl = dot(geometryNormal, directLight.direction); reflectedLight.directDiffuse = was + directLight.color * softTurn(nl) * BRDF_Lambert(material.diffuseColor); }
      #undef RE_Direct
      #define RE_Direct RE_Direct_Skin`);
    f = swap(f, '#include <lights_fragment_end>', `#include <lights_fragment_end>
      #if NUM_DIR_LIGHTS > 0
      { vec3 L = directionalLights[0].direction; float back = pow(saturate(dot(-normalize(L + geometryNormal * .25), geometryViewDir) * .6 + .4), 2.2) * saturate(.55 - dot(geometryNormal, L) * .9);
        reflectedLight.directDiffuse += directionalLights[0].color * through * diffuseColor.rgb * vDeep.a * back * .055; }
      #endif
      #ifdef USE_SHEEN
      { float k = smoothstep(.006, .034, dot(diffuseColor.rgb, vec3(.3, .59, .11))); sheenSpecularDirect = min(sheenSpecularDirect, vec3(.50, .36, .23)) * k; sheenSpecularIndirect *= k; }
      #endif
      { float o = vDeep.g; reflectedLight.indirectDiffuse *= mix(vec3(.75, .30, .22), vec3(1.0), smoothstep(0.0, .75, o)); reflectedLight.indirectSpecular *= smoothstep(.05, .8, o); reflectedLight.directSpecular = min(reflectedLight.directSpecular, vec3(1.25, .86, .52)); /* grazing sun shines golden on skin, never white */ reflectedLight.directSpecular *= smoothstep(.1, .7, o) * mix(.22, 1.0, smoothstep(.006, .034, dot(diffuseColor.rgb, vec3(.3, .59, .11)))); reflectedLight.indirectSpecular *= mix(.45, 1.0, smoothstep(.006, .034, dot(diffuseColor.rgb, vec3(.3, .59, .11)))); reflectedLight.directDiffuse *= smoothstep(.06, .46, o) * mix(.40, 1.0, smoothstep(.006, .034, dot(diffuseColor.rgb, vec3(.3, .59, .11)))); }`);
    s.fragmentShader = calm(lined(f), 2.6);
  });
}

/** What all eyes share: the harbour as his head sees it (mirror.js), the way from the world into his head, and the bright wall of cloud in front of him (light.js FILL). */
export const EYES = { mirror: { value: null }, toHead: { value: new THREE.Matrix3() }, cloudAt: { value: new THREE.Vector3(-.50, .34, .86).normalize() }, sunAt: { value: new THREE.Vector3(-.565, .37, -.74).normalize() } };
/** The eyeball. uv: degrees from the middle of the pupil, to the side and up. Two rays are followed for every point of it: one is thrown back by the cornea and sees sky, sea, planks, or his own lashes, brow, nose and cheek;
 *  the other is bent by the cornea and lands on the iris behind it, which the light coming in on one side brightens on the other. */
export function eye({ iris, aim = [0, 0] }) {
  const m = new THREE.MeshPhysicalMaterial({ roughness: .5, metalness: 0, specularIntensity: 0, ior: 1.38, envMapIntensity: 1.0 });
  return patch(m, 'eye', s => {
    Object.assign(s.uniforms, EYES, { iris: { value: iris }, wide: { value: 1 }, aim: { value: [1, -1].map(q => { const z = new THREE.Vector3(q * Math.tan(aim[0] * Math.PI / 180), -Math.tan(aim[1] * Math.PI / 180), 1).normalize(); return new THREE.Matrix3().setFromMatrix4(new THREE.Matrix4().makeRotationFromQuaternion(new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), z))) }) } });      // where the pupil sits on the ball (crew/visage.py AIM)
    s.vertexShader = swap(swap(s.vertexShader, '#include <common>', '#include <common>\n uniform mat3 aim[2]; attribute vec2 dirs; varying vec2 vDirs; varying vec3 vLook; varying mat3 vOut; varying float vSide;'), '#include <project_vertex>', `#include <project_vertex>
      vDirs = dirs; { vec3 toEye = cameraPosition - (modelMatrix * vec4(transformed, 1.0)).xyz; vSide = position.x > 0.0 ? 1.0 : -1.0; vOut = mat3(skinMatrix) * (position.x > 0.0 ? aim[0] : aim[1]); vLook = toEye * vOut; }`);
    let f = swap(s.fragmentShader, '#include <common>', `#include <common>
      uniform sampler2D iris; uniform samplerCube mirror; uniform mat3 toHead; uniform vec3 cloudAt, sunAt; uniform float wide; varying vec2 vDirs; varying vec3 vLook; varying mat3 vOut; varying float vSide;
      float speck(vec2 p){ return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
      float cloud(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f); return mix(mix(speck(i), speck(i + vec2(1, 0)), f.x), mix(speck(i + vec2(0, 1)), speck(i + vec2(1, 1)), f.x), f.y); }
      const float IR = 24.0, LIM = 29.0;      // degrees from the pupil's middle to the edge of the iris, and to where the cornea rises out of the ball
      vec3 eyeN, eyeV; float eyeA, eyeIris;
      /** The outside of the ball at the angle a, as it was built (crew/visage.py): 14.59 mm, and the cornea a millimetre higher in the middle. */
      vec3 skinOf(vec2 d, float a){ float A = radians(a), l = radians(LIM), x = min(A / l, 1.0), r = 14.59 + 1.05 * pow(max(1.0 - x * x, 0.0), 1.4), dr = x < 1.0 ? -1.05 * 2.8 * x / l * pow(max(1.0 - x * x, 1e-4), .4) : 0.0; return normalize(r * vec3(sin(A) * d, cos(A)) - dr * vec3(cos(A) * d, -sin(A))); }
      /** What a ray meets that leaves the eye in the direction w of the world: h is the same direction in his head. soft: how much the wet white blurs it. */
      vec3 seen(vec3 w, float soft){
        vec3 h = toHead * w; float e = degrees(asin(clamp(h.y, -1.0, 1.0))), a = degrees(atan(h.x, h.z)) * vSide;      // e: up, a: towards the temple, minus towards the nose
        vec3 far = textureLod(mirror, w, 1.2 + 3.0 * soft).rgb; far = min(far, vec3(6.0)) * vec3(.44, .47, .49);      // half of what stands there: under an open sky the whole of it would wash the brown out
        // the wall of bright cloud: ragged, not a window
        { vec3 cx = normalize(cross(vec3(0.0, 1.0, 0.0), cloudAt)), cy = cross(cloudAt, cx); vec2 q = vec2(dot(w, cx), dot(w, cy)) / max(dot(w, cloudAt), .02); float rag = cloud(q * 7.0 + 3.0) * .6 + cloud(q * 17.0) * .4, b = max(abs(q.x) / .22, abs(q.y + .03 * sin(q.x * 9.0)) / .23); far += vec3(.66, .87, 1.0) * 24.0 * step(0.0, dot(w, cloudAt)) * smoothstep(1.12 + soft, .62 - .5 * soft, b + (rag - .5) * .75) * (.55 + .45 * smoothstep(-.25, .25, q.y)) / (1.0 + 2.2 * soft); }
        far += vec3(1.0, .74, .45) * 260.0 * pow(max(dot(w, sunAt), 0.0), 2600.0 / (1.0 + 20.0 * soft));
        // his own face in the way: lashes as a comb with gaps, then lid and brow; the nose on one side, the cheek below
        float comb = cloud(vec2(a * .34 + e * .05, 2.0 + vSide)) * .66 + cloud(vec2(a * .80 - e * .08, 9.0)) * .34, lash = smoothstep(15.0, 33.0, e) * smoothstep(.36, .60, comb), brow = smoothstep(26.0, 41.0, e + 3.0 * comb), nose = smoothstep(-42.0, -58.0, a) * smoothstep(38.0, 20.0, abs(e + 8.0)), cheek = smoothstep(-34.0, -50.0, e);
        vec3 skin = vec3(.36, .19, .12); far = mix(far, vec3(.012, .008, .007), lash * .92); far = mix(far, vec3(.030, .018, .013), brow); far = mix(far, skin * .55, nose); return mix(far, skin * .5, cheek);
      }`);
    f = swap(f, '#include <map_fragment>', `#include <map_fragment>
      { float a = length(vDirs); vec2 d = a > 1e-4 ? vDirs / a : vec2(0.0); vec3 at = vec3(sin(radians(a)) * d, cos(radians(a))), n = skinOf(d, a), v = normalize(vLook); if (a > 27.0) { vec2 w = vDirs * .42; n = normalize(n + vec3(cloud(w) - .5, cloud(w + 17.0) - .5, 0.0) * .05 * smoothstep(27.0, 34.0, a)); } eyeN = n; eyeV = v; eyeA = a;
        // the bent ray, down to the iris
        vec3 bent = refract(-v, n, 1.0 / 1.336); float plane = cos(radians(IR)) - .035; vec2 hit = at.xy; float t = (plane - at.z) / min(bent.z, -.05); hit += bent.xy * max(t, 0.0); float R = sin(radians(IR)), r = length(hit) / R; vec2 q = hit / R;
        float pr = .315 * wide, k = r < pr ? r * .32 / pr : .32 + (r - pr) * .68 / (1.0 - pr); vec2 uv = .5 + (r > 1e-4 ? q / r : vec2(0.0)) * vec2(1, -1) * k * .223; vec2 gx = dFdx(uv) * 512.0, gy = dFdy(uv) * 512.0; float lod = .5 * log2(max(max(dot(gx, gx), dot(gy, gy)), 1e-6)); /* never so coarse that the pale rim of the picture runs into the iris: from three metres his eyes would turn grey */ vec3 fine = textureLod(iris, uv, clamp(lod + .2, 0.0, 2.6)).rgb, broad = textureLod(iris, uv, clamp(lod + 3.6, 0.0, 3.8)).rgb, ir = mix(broad, fine, .72); ir = pow(ir, vec3(1.08)) * vec3(.80, 1.04, .82);
        // light that comes in on one side gathers on the other side of the iris; its threads stand out against it
        vec3 L = normalize(cloudAt * vOut + vec3(0.0, .28, 0.0)); vec2 l = L.xy / max(length(L.xy), .001); float gather = smoothstep(-.55, .95, dot(q, -l)) * min(length(L.xy) * 1.7, 1.0) * smoothstep(1.06, .80, r), relief = dot(fine - textureLod(iris, uv + l * vec2(1, -1) * .0045, clamp(lod + .2, 0.0, 2.6)).rgb, vec3(.33)) * 5.0 * smoothstep(3.0, 1.0, lod);
        ir *= .42 + 1.12 * gather; ir *= 1.0 + clamp(relief, -.35, .5); ir += vec3(.026, .012, .003) * gather * smoothstep(pr, .62, r) * smoothstep(1.0, .75, r);
        ir *= mix(1.0, .20, smoothstep(.70, 1.0, r)); ir *= mix(.62, 1.0, smoothstep(pr, pr + .22, r)); ir = mix(vec3(.0025), ir, smoothstep(pr - .05, pr + .06, r));
        // the white: never white, warmer and darker towards the corners, fine vessels, a grey-blue seam round the iris
        float side = abs(vDirs.x + vSide * 0.0) / 58.0, corner = smoothstep(.30, 1.05, length(vec2(side, vDirs.y / 75.0))); vec3 white = mix(vec3(.455, .415, .385), vec3(.285, .165, .130), corner); vec2 p = vec2(atan(d.y, d.x) * 7.0 + cloud(vDirs * .10) * 4.0, a * .055); float vein = pow(1.0 - abs(2.0 * cloud(p) - 1.0), 9.0) + .7 * pow(1.0 - abs(2.0 * cloud(p * vec2(2.3, 1.7) + 5.0) - 1.0), 12.0); white = mix(white, vec3(.48, .12, .09), min(vein, 1.0) * .30 * smoothstep(29.0, 52.0, a)); white *= mix(vec3(1.0), vec3(.70, .76, .80), smoothstep(IR + 8.0, IR, a));
        float limb = smoothstep(IR + 3.0, IR - 2.4, a + (cloud(vec2(atan(d.y, d.x) * 9.0, 1.0)) - .5) * 1.1); eyeIris = limb; diffuseColor.rgb = mix(white, ir, limb); }`);
    // the iris is a flat disc behind the glass, not a part of the round outside
    f = swap(f, '#include <normal_fragment_begin>', '#include <normal_fragment_begin>\n { vec3 w = vOut * mix(eyeN, vec3(0.0, 0.0, 1.0), eyeIris); normal = normalize((viewMatrix * vec4(w, 0.0)).xyz); }');
    // light spreads inside the white: no hard edge where the sun stops. Then the mirrored ray, as much of it as the wet surface throws back at this angle
    f = swap(f, '#include <lights_fragment_end>', `#include <lights_fragment_end>
      reflectedLight.directDiffuse *= mix(vec3(.60, .56, .53), vec3(.80), eyeIris); reflectedLight.indirectDiffuse *= .92; { float c = max(dot(eyeN, eyeV), 0.0), back = .0256 + .9744 * pow(1.0 - c, 5.0), dull = smoothstep(IR + 2.0, IR + 11.0, eyeA); reflectedLight.directSpecular = vec3(0.0); reflectedLight.indirectSpecular = seen(vOut * reflect(-eyeV, eyeN), dull * .55) * min(back, .5) * mix(1.3, 1.0, dull); }`);
    s.fragmentShader = calm(f, 5.0);
  });
}

/** Hair strips that always face the viewer and are never thinner than most of a pixel: thinner ones turn paler instead. */
export function hair({ morphs = false, glow = 1 }) {
  const m = new THREE.MeshPhysicalMaterial({ roughness: .55, metalness: 0, transparent: true, depthWrite: false, side: THREE.DoubleSide, specularIntensity: .4 });
  return patch(m, 'hair' + morphs, s => {
    Object.assign(s.uniforms, { high: hair.high, glow: { value: glow } });
    s.vertexShader = swap(swap(s.vertexShader, '#include <common>', '#include <common>\n attribute vec4 strand; attribute vec2 along; attribute vec3 tone; uniform float high; varying float vFade; varying vec3 vTone; varying float vAlong;'), '#include <project_vertex>', `
      vec4 mvPosition = vec4(transformed, 1.0); mvPosition = modelViewMatrix * mvPosition; { mat3 sk = mat3(boneTexture_dir(skinIndex, skinWeight)); vec3 dv = normalize(mat3(modelViewMatrix) * (sk * strand.xyz)); vec3 sd = normalize(cross(dv, -mvPosition.xyz)); float px = -mvPosition.z / (projectionMatrix[1][1] * high * .5); float half_ = along.y, least = px * .55; vFade = clamp(half_ / least, 0.0, 1.0) * (1.0 - smoothstep(.0009, .0022, px)); mvPosition.xyz += sd * strand.w * max(half_, least * step(1e-6, along.y)); }
      vTone = tone; vAlong = along.x; gl_Position = projectionMatrix * mvPosition;`);
    s.vertexShader = swap(s.vertexShader, 'void main() {', 'mat4 boneTexture_dir(vec4 i, vec4 w){ return getBoneMatrix(i.x) * w.x + getBoneMatrix(i.y) * w.y + getBoneMatrix(i.z) * w.z + getBoneMatrix(i.w) * w.w; }\nvoid main() {');
    let f = swap(s.fragmentShader, '#include <common>', '#include <common>\n varying float vFade; varying vec3 vTone; varying float vAlong; uniform float glow;');
    f = swap(f, '#include <map_fragment>', 'diffuseColor.rgb = vTone; diffuseColor.a = vFade * (1.0 - .55 * vAlong); if (diffuseColor.a < .01) discard;');
    f = swap(f, '#include <normal_fragment_begin>', '#include <normal_fragment_begin>\n normal = normalize(vNormal); nonPerturbedNormal = normal;');
    f = swap(f, '#include <lights_fragment_end>', `#include <lights_fragment_end>
      #if NUM_DIR_LIGHTS > 0
      { float back = pow(saturate(dot(-directionalLights[0].direction, geometryViewDir)), 2.0), up = saturate(dot(geometryNormal, directionalLights[0].direction) * .8 + .35), rim = pow(1.0 - saturate(dot(geometryNormal, geometryViewDir)), 1.5);
        reflectedLight.directDiffuse += directionalLights[0].color * (vTone * 1.2 + vec3(.10, .055, .026)) * back * up * rim * glow; }
      #endif`);
    s.fragmentShader = calm(f, 1.4);
  });
}
hair.high = { value: 1080 };

/** The shade both lids throw on the ball, uneven above, where it comes through the lashes; and the thin line of water that stands on the edge of the lower lid. uv: how dark; degrees from the edge of the lower lid (above: -99). */
export function shade() { const m = new THREE.MeshBasicMaterial({ transparent: true, depthWrite: false, color: 0x000000, toneMapped: false }); return patch(m, 'shade', s => { s.vertexShader = swap(swap(s.vertexShader, '#include <common>', '#include <common>\n attribute vec2 dirs; varying vec2 vDark; varying float vAlong;'), '#include <begin_vertex>', '#include <begin_vertex>\n vDark = dirs; vAlong = position.x * 1000.0;'); s.fragmentShader = swap(swap(s.fragmentShader, '#include <common>', `#include <common>
      varying vec2 vDark; varying float vAlong; float dot1(float x){ return fract(sin(x * 91.7) * 4375.85); } float bead(float x){ float i = floor(x), f = fract(x); f = f * f * (3.0 - 2.0 * f); return mix(dot1(i), dot1(i + 1.0), f); }`), '#include <map_fragment>', `float low = step(-50.0, vDark.y), dark = vDark.x * mix(.66 + .24 * bead(vAlong * 2.1), .50, low), wet = low * exp(-pow((vDark.y + 1.15) / .62, 2.0)) * (.16 + .84 * smoothstep(.35, .85, bead(vAlong * .75 + 3.0))) * .62; diffuseColor = vec4(mix(vec3(.030, .010, .007), vec3(.72, .80, .84), wet), max(dark, wet));`) }) }
export function teeth() { const m = painted({ rough: .30, key: 'teeth' }); m.envMapIntensity = .55; m.specularIntensity = .7; m.color.setRGB(1.0, .815, .68); return m }
export function brass(tiles) { const m = cloth({ tiles, vertex: true, rough: .27, metal: 1, tint: new THREE.Color(.87, .53, .165), key: 'brass' }); m.envMapIntensity = 1.0; return m }
/** Plain things coloured by their points. */
export function painted({ rough = .5, metal = 0, coat = 0, key = '' }) { const m = new THREE.MeshPhysicalMaterial({ roughness: rough, metalness: metal, vertexColors: true, clearcoat: coat, clearcoatRoughness: .3 }); return patch(m, 'painted' + key, s => { s.fragmentShader = swap(s.fragmentShader, '#include <color_fragment>', 'diffuseColor.rgb *= vColor.rgb * vColor.rgb;') }) }
