# image-reco2

摄像头实时识别并画框标记（本地 `coco-ssd`），并提供每 10 秒调用一次视觉 API 的备用识别方案。

## 快速开始

1. 安装依赖：

```bash
npm install
```

2. 配置环境变量：

```bash
cp .env.example .env
```

然后在 `.env` 中填入你的 `ARK_API_KEY`。

3. 启动服务：

```bash
npm start
```

4. 打开浏览器访问：

`http://localhost:3000`

## 说明

- 实时画框：浏览器本地模型完成，不依赖后端 API。
- 备用方案：按设定间隔（默认 10 秒）抓取视频帧，通过后端 `/api/vision` 代理调用火山方舟视觉 API。
- 为了安全，不要把 API Key 直接写在前端代码里。
