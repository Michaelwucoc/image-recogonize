const express = require("express");
const dotenv = require("dotenv");
const path = require("path");

dotenv.config();

const app = express();
const port = Number(process.env.PORT || 3000);

const arkApiKey = process.env.ARK_API_KEY;
const arkModel = process.env.ARK_MODEL || "doubao-seed-2-0-pro-260215";
const arkEndpoint =
  process.env.ARK_ENDPOINT || "https://ark.cn-beijing.volces.com/api/v3/responses";

const isOpenAICompat = /\/chat\/completions/.test(arkEndpoint);

const PROMPT_TEXT =
  '请先识别画面中的主要物品，然后重点推测人物正在做什么。请严格只返回 JSON，不要 markdown 代码块，不要额外解释。JSON 结构如下：{"objects":["物品1","物品2"],"person_action":{"summary":"一句中文动作描述，若无人则写未检测到人物","confidence":0-1,"reason":"简短依据"}}';

function buildPayload(imageDataUrl) {
  if (isOpenAICompat) {
    return {
      model: arkModel,
      messages: [
        {
          role: "user",
          content: [
            {
              type: "image_url",
              image_url: { url: imageDataUrl }
            },
            {
              type: "text",
              text: PROMPT_TEXT
            }
          ]
        }
      ],
      max_tokens: 1024
    };
  }

  return {
    model: arkModel,
    input: [
      {
        role: "user",
        content: [
          { type: "input_image", image_url: imageDataUrl },
          { type: "input_text", text: PROMPT_TEXT }
        ]
      }
    ]
  };
}

function extractText(data) {
  if (!data || typeof data !== "object") return "";

  if (Array.isArray(data.choices) && data.choices.length > 0) {
    const msg = data.choices[0].message || data.choices[0];
    if (typeof msg.content === "string") return msg.content.trim();
  }

  if (Array.isArray(data.output)) {
    const texts = [];
    for (const item of data.output) {
      if (!item || !Array.isArray(item.content)) continue;
      for (const c of item.content) {
        if (c && c.type === "output_text" && typeof c.text === "string") {
          texts.push(c.text.trim());
        }
      }
    }
    if (texts.length) return texts.join("\n").trim();
  }

  return "";
}

app.use(express.json({ limit: "10mb" }));
app.use(express.static(path.join(__dirname, "public")));

app.get("/api/health", (_req, res) => {
  res.json({
    ok: true,
    apiConfigured: Boolean(arkApiKey),
    model: arkModel,
    format: isOpenAICompat ? "openai-compat" : "ark-responses"
  });
});

app.post("/api/vision", async (req, res) => {
  const requestStarted = Date.now();
  console.log(
    `[vision] request received at ${new Date().toISOString()} format=${
      isOpenAICompat ? "openai" : "ark"
    }`
  );
  try {
    if (!arkApiKey) {
      console.warn("[vision] missing ARK_API_KEY");
      return res.status(500).json({
        ok: false,
        error: "ARK_API_KEY 未配置，请在 .env 中设置。"
      });
    }

    const { imageDataUrl } = req.body || {};
    if (!imageDataUrl || typeof imageDataUrl !== "string") {
      console.warn("[vision] invalid payload: missing imageDataUrl");
      return res.status(400).json({
        ok: false,
        error: "缺少 imageDataUrl。"
      });
    }

    const payload = buildPayload(imageDataUrl);

    const upstream = await fetch(arkEndpoint, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${arkApiKey}`,
        "Content-Type": "application/json"
      },
      body: JSON.stringify(payload)
    });

    const data = await upstream.json();
    if (!upstream.ok) {
      console.error(
        `[vision] upstream error status=${upstream.status} duration=${Date.now() - requestStarted}ms`
      );
      return res.status(upstream.status).json({
        ok: false,
        error: "上游 API 返回错误",
        details: data
      });
    }

    const text = extractText(data);
    console.log(
      `[vision] success status=${upstream.status} duration=${Date.now() - requestStarted}ms text_len=${text.length}`
    );

    return res.json({
      ok: true,
      text,
      raw: data
    });
  } catch (error) {
    console.error(
      `[vision] internal error duration=${Date.now() - requestStarted}ms message=${
        error instanceof Error ? error.message : String(error)
      }`
    );
    return res.status(500).json({
      ok: false,
      error: "请求视觉 API 失败",
      details: error instanceof Error ? error.message : String(error)
    });
  }
});

app.listen(port, () => {
  console.log(`Server running at http://localhost:${port}`);
});
