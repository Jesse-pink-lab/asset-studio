// clay run dev/film.ts --headless --size 1920x1080 --fixed-fps 60 --frames N --capture-video tour.mp4 : the tour, drawn larger and scaled down.
import { lateUpdate, play, update } from "../main";
play.scale = 1.5;
export { lateUpdate, update };
