const express = require("express");
const dotenv = require("dotenv");
const path = require("path");

dotenv.config();

const app = express();
const port = Number(process.env.PORT || 3000);

// API 配置（简化命名）
const apiKey = process.env.API_KEY;
const model = process.env.MODEL || "qwen3.5-0.8b";
let endpoint = process.env.ENDPOINT || "http://localhost:11434/v1/chat/completions";
const apiType = process.env.TYPE || "openai"; // openai, openai-response 或 ark

// 根据 TYPE 判断 API 类型
const isOpenAICompat = apiType === "openai";
const isOpenAIResponse = apiType === "openai-response";

// 规范化 ENDPOINT：如果是不完整路径，自动补全为完整路径
function normalizeEndpoint(ep, type) {
  ep = ep.trim();
  if (ep.endsWith("/chat/completions") || ep.endsWith("/responses")) return ep;

  const suffix = type === "openai-response" ? "/responses" : "/chat/completions";

  if (ep.endsWith("/v1/") || ep.endsWith("/v1")) {
    return ep.replace(/\/v1\/?$/, `/v1${suffix}`);
  }
  if (ep.endsWith("/")) {
    return `${ep}v1${suffix}`;
  }
  if (!ep.includes("/v1") && !ep.includes("/chat/completions") && !ep.includes("/responses")) {
    return `${ep}/v1${suffix}`;
  }
  return ep;
}

// 应用规范化
endpoint = normalizeEndpoint(endpoint, apiType);

// Prompt 文本
const PROMPT_WITH_FORMAT = `请先识别画面中的主要物品，然后重点推测人物正在做什么。请严格只返回 JSON，不要 markdown 代码块，不要额外解释。JSON 结构如下：{"objects":["物品1","物品2"],"person_action":{"summary":"一句话中文动作描述，若无人则写未检测到人物","confidence":0-1,"reason":"简短依据"}}`;
const PROMPT_SHORT = `请先识别画面中的主要物品，然后重点推测人物正在做什么。若画面中无人，则将人物动作描述写为"未检测到人物"。`;

// 运行时检测：端点是否真正支持结构化输出（json_schema）
let schemaSupported = null; // null=未知 true=支持 false=不支持

function isJsonWrapped(text) {
  // 如果返回被 markdown 代码块包裹，说明 json_schema 未生效
  return /```(?:json)?\s*\n/i.test(text);
}

function detectSchemaSupport(text) {
  if (schemaSupported !== null) return;
  // 如果被 markdown 代码块包裹，说明 json_schema 未生效
  if (isJsonWrapped(text)) {
    schemaSupported = false;
  } else {
    // 尝试直接解析为 JSON，不是有效 JSON 则也说明 json_schema 未生效
    try { JSON.parse(text); schemaSupported = true; }
    catch { schemaSupported = false; }
  }
  console.log(`[vision] structured output detected: ${schemaSupported ? "supported" : "NOT supported"}, will ${schemaSupported ? "use" : "fall back to prompt-based format"}`);
}

function getPrompt() {
  // 已知不支持时，用带格式说明的 prompt；未知或支持时用精简 prompt
  return schemaSupported === false ? PROMPT_WITH_FORMAT : PROMPT_SHORT;
}

const SCHEMA = {
  type: "object",
  properties: {
    objects: { type: "array", items: { type: "string" } },
    person_action: {
      type: "object",
      properties: {
        summary: { type: "string" },
        confidence: { type: "number" },
        reason: { type: "string" }
      },
      required: ["summary", "confidence", "reason"]
    }
  },
  required: ["objects", "person_action"]
};

const SCHEMA_WRAPPER = {
  name: "vision_output",
  schema: SCHEMA
};

function shouldUseSchema() {
  return schemaSupported !== false;
}

function buildPayload(imageDataUrl) {
  const prompt = getPrompt();
  const useSchema = shouldUseSchema();

  // openai 和 ark 均使用 Chat Completions 格式
  if (isOpenAICompat || apiType === "ark") {
    const payload = {
      model: model,
      messages: [
        {
          role: "user",
          content: [
            { type: "image_url", image_url: { url: imageDataUrl } },
            { type: "text", text: prompt }
          ]
        }
      ],
      max_tokens: 1024
    };
    if (useSchema) {
      payload.response_format = { type: "json_schema", json_schema: SCHEMA_WRAPPER };
    }
    return payload;
  }

  // OpenAI Responses 格式（v1/responses）
  const payload = {
    model: model,
    input: [
      {
        type: "message",
        role: "user",
        content: [
          { type: "input_image", image_url: imageDataUrl },
          { type: "input_text", text: prompt }
        ]
      }
    ],
    temperature: 0.7,
    max_output_tokens: 1024
  };
  if (useSchema) {
    payload.text = {
      format: { type: "json_schema", name: SCHEMA_WRAPPER.name, schema: SCHEMA_WRAPPER.schema }
    };
  }
  return payload;
}

function extractJsonFromText(text) {
  if (!text || typeof text !== "string") return null;
  // 优先直接解析
  try { return JSON.parse(text); } catch {}

  // 回退：剥离 markdown 代码块后解析
  try {
    const cleaned = text.replace(/```(?:json)?/gi, "").replace(/```/g, "").trim();
    const start = cleaned.indexOf("{");
    const end = cleaned.lastIndexOf("}");
    if (start === -1 || end === -1 || end <= start) return null;
    return JSON.parse(cleaned.slice(start, end + 1));
  } catch {}
  return null;
}

function stripMarkdownJson(text) {
  if (!text || typeof text !== "string") return text;
  // 如果被 markdown 代码块包裹，剥离并提取纯 JSON
  try {
    const cleaned = text.replace(/```(?:json)?/gi, "").replace(/```/g, "").trim();
    const start = cleaned.indexOf("{");
    const end = cleaned.lastIndexOf("}");
    if (start !== -1 && end !== -1 && end > start) {
      const extracted = cleaned.slice(start, end + 1);
      // 验证提取的内容是否为合法 JSON
      JSON.parse(extracted);
      return extracted;
    }
  } catch {}
  return text;
}

function extractText(data, isResponseFormat = false) {
  if (!data || typeof data !== "object") return "";

  // OpenAI Responses 格式提取（v1/responses）
  if (isResponseFormat && Array.isArray(data.output)) {
    for (const item of data.output) {
      if (item?.type === "output_text" && typeof item.text === "string") {
        return item.text.trim();
      }
    }
  }

  // Chat Completions 格式提取（openai 和 ark 均使用）
  if (Array.isArray(data.choices) && data.choices.length > 0) {
    const msg = data.choices[0].message || data.choices[0];
    if (typeof msg.content === "string") return msg.content.trim();
    if (typeof msg.text === "string") return msg.text.trim();
  }

  // 通用 fallback
  if (data.output_text) return data.output_text;

  return "";
}

app.use(express.json({ limit: "10mb" }));
app.use(express.static(path.join(__dirname, "public")));

// 健康检查端点
app.get("/api/health", (_req, res) => {
  let format = "unknown";
  if (isOpenAICompat || apiType === "ark") format = "openai-chat-completions";
  
  res.json({
    ok: true,
    apiConfigured: Boolean(apiKey),
    model: model,
    type: apiType,
    format
  });
});

// 视觉识别端点
app.post("/api/vision", async (req, res) => {
  const requestStarted = Date.now();
  console.log(
    `[vision] request received at ${new Date().toISOString()} type=${apiType}`
  );
  try {
    if (!apiKey) {
      console.warn("[vision] missing API_KEY");
      return res.status(500).json({
        ok: false,
        error: "API_KEY 未配置，请在 .env 中设置。"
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

    console.log(`[vision] calling endpoint: ${endpoint} type=${apiType}`);

    const upstream = await fetch(endpoint, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${apiKey}`,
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

    const rawText = extractText(data, isOpenAIResponse);
    detectSchemaSupport(rawText);
    const text = stripMarkdownJson(rawText);
    const parsed = extractJsonFromText(rawText);
    console.log(
      `[vision] success status=${upstream.status} duration=${Date.now() - requestStarted}ms text_len=${text.length} parsed=${parsed ? "yes" : "no"}`
    );

    return res.json({
      ok: true,
      text,
      parsed,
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
