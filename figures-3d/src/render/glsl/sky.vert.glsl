varying vec3 vDir;
void main() {
    vDir = position;
    vec4 p = projectionMatrix * vec4((viewMatrix * vec4(position, 0.0)).xyz, 1.0);
    p.z = 0.0;
    gl_Position = p;
}
