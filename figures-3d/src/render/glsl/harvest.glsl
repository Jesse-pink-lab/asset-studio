// What the mowers have cut (src/life/harvest.ts writes it): shared by the corn and by the ground under it.
uniform vec4 uField; // x, z, cos, sin of the cornfield
uniform vec4 uEdge;  // where the corn begins, width of a swath, the mower's line in it, reach of the blade
uniform vec4 uMow[2]; // lane, place along the field before and after this stroke, direction of the blade
/** 0 standing .. 1 cut, for a plant with its foot here. */
float mown(vec2 foot) {
    vec2 q = foot - uField.xy;
    float u = q.x * uField.z - q.y * uField.w - uEdge.x, v = q.x * uField.w + q.y * uField.z, lane = floor(u / uEdge.y), cut = 0.0;
    if (u < 0.0 || abs(v) > 12.6) return 0.0;
    for (int i = 0; i < 2; i++) {
        if (mod(lane, 2.0) != float(i)) continue;
        vec4 m = uMow[i];
        if (lane < m.x) return 1.0;
        if (lane > m.x) return 0.0;
        // In the mower's own frame: x to the left, y ahead.
        float x = lane * uEdge.y + uEdge.z - u, ahead = sqrt(max(uEdge.w * uEdge.w - x * x, 0.0));
        if (m.y - v < ahead) return 1.0;
        if (m.z - v < ahead) cut = clamp((m.w + 0.22 - atan(x, m.z - v)) / 0.55, 0.0, 1.0);
    }
    return cut;
}
