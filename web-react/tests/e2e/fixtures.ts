import { test as base, expect } from '@playwright/test';

// Use a deterministic MediaStream instead of the host's intermittently stalled
// fake camera driver. Video playback, canvas capture and track cleanup stay real.
export const test = base.extend({
  page: async ({ page }, use) => {
    await page.addInitScript(() => {
      const state = window as typeof window & { cameraRequests: number; resizeCamera: (width: number, height: number) => void };
      state.cameraRequests = 0;
      const nativePlay = HTMLVideoElement.prototype.play;
      const nativePause = HTMLVideoElement.prototype.pause;
      const videoClocks = new WeakMap<HTMLVideoElement, { time: number; startedAt: number; paused: boolean }>();
      HTMLVideoElement.prototype.play = function () {
        if (this.id !== 'drive-video') return nativePlay.call(this);
        Object.defineProperty(this, 'videoWidth', { configurable: true, value: 1280 });
        Object.defineProperty(this, 'videoHeight', { configurable: true, value: 720 });
        const clock = { time: 0, startedAt: performance.now(), paused: false };
        Object.defineProperty(this, 'currentTime', {
          configurable: true,
          get: () => clock.time + (clock.paused ? 0 : (performance.now() - clock.startedAt) / 1000),
          set: (value: number) => { clock.time = value; clock.startedAt = performance.now(); },
        });
        Object.defineProperty(this, 'paused', {
          configurable: true,
          get: () => clock.paused,
        });
        videoClocks.set(this, clock);
        return Promise.resolve();
      };
      HTMLVideoElement.prototype.pause = function () {
        if (this.id === 'drive-video') {
          const clock = videoClocks.get(this);
          if (clock) {
            clock.time = this.currentTime;
            clock.paused = true;
          }
          return;
        }
        nativePause.call(this);
      };
      navigator.mediaDevices.getUserMedia = async () => {
        state.cameraRequests++;
        const canvas = document.createElement('canvas');
        canvas.width = 640; canvas.height = 480;
        state.resizeCamera = (width, height) => { canvas.width = width; canvas.height = height; };
        const context = canvas.getContext('2d')!;
        const draw = () => {
          const gradient = context.createLinearGradient(0, 0, canvas.width, canvas.height);
          gradient.addColorStop(0, '#293852'); gradient.addColorStop(1, '#adc5e6');
          context.fillStyle = gradient; context.fillRect(0, 0, canvas.width, canvas.height);
        };
        draw();
        const stream = canvas.captureStream(20);
        const timer = setInterval(draw, 50);
        const track = stream.getVideoTracks()[0], stop = track.stop.bind(track);
        track.stop = () => { clearInterval(timer); stop(); };
        return stream;
      };
    });
    await use(page);
  },
});
export { expect };
