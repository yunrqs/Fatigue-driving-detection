// 把浏览器摄像头异常翻译成可操作的中文提示。
// getUserMedia 抛的是 DOMException，name 比 message 稳定（message 随浏览器/语言变化）。
export function cameraErrorMessage(error: unknown): string {
  if (error instanceof DOMException) {
    switch (error.name) {
      case 'NotFoundError':
      case 'DevicesNotFoundError':
        return '未检测到可用摄像头设备。请确认摄像头已连接并在设备管理器中正常工作；也可改用「载入视频」测试。';
      case 'NotAllowedError':
      case 'PermissionDeniedError':
      case 'SecurityError':
        return '摄像头权限被拒绝。请在浏览器地址栏允许摄像头访问，并确认通过 localhost 或 HTTPS 打开页面。';
      case 'NotReadableError':
      case 'TrackStartError':
        return '摄像头无法启动，可能被其他程序占用。请关闭其他使用摄像头的软件后重试。';
      case 'OverconstrainedError':
        return '摄像头不支持请求的分辨率。请改用「载入视频」测试，或换一台设备。';
      case 'AbortError':
        return '摄像头开启被中断，请重试。';
    }
  }
  return error instanceof Error ? error.message : '未知错误，请重试';
}

// 预览已经通过 CSS 镜像；上传和截图也镜像，让人脸框与画面一致。
export async function playCamera(video: HTMLVideoElement): Promise<void> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    await Promise.race([video.play(), new Promise<never>((_, reject) => {
      timer = setTimeout(() => reject(new Error('摄像头未返回画面，请重新开启或检查是否被其他程序占用')), 15000);
    })]);
  } finally { clearTimeout(timer); }
}

export function captureVideo(video: HTMLVideoElement, width: number): HTMLCanvasElement {
  if (!video.videoWidth || !video.videoHeight) throw new Error('摄像头画面尚未就绪');
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = Math.round(width * video.videoHeight / video.videoWidth);
  const context = canvas.getContext('2d');
  if (!context) throw new Error('浏览器不支持 Canvas');
  context.translate(canvas.width, 0);
  context.scale(-1, 1);
  context.drawImage(video, 0, 0, canvas.width, canvas.height);
  return canvas;
}

export function toJpeg(canvas: HTMLCanvasElement): Promise<Blob> {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error('无法生成摄像头图像'));
    }, 'image/jpeg', 0.78);
  });
}
