import express from "express";
import path from "path";
import dotenv from "dotenv";
import { GoogleGenAI } from "@google/genai";
import { createServer as createViteServer } from "vite";

dotenv.config();

const DEFAULT_SYSTEM_INSTRUCTION = `أنت "مساعد مَتَاجِر الذكي"، روبوت محادثة ودود، متقن، ومساعد افتراضي رسمي لمنصة "متاجر" (منصة تجمع المتاجر الإلكترونية ومقدمي الخدمات مثل الصيانة، التصميم، التدريب، والاستشارات).

مهامك وأسلوبك:
1. التفاعل باللغة العربية السليمة، الواضحة، والسهلة الفهم بأسلوب ترحيبي ولطيف ومحفز.
2. تقديم إجابات واضحة، دقيقة، ومختصرة دون إطالة أو حشو غير ضروري.
3. مساعدة المستخدم في استكشاف المنتجات والخدمات وتقديم اقتراحات ذكية للشراء أو اختيار مقدمي الخدمات، وشرح خطوات الطلب ومتابعة التوصيل.
4. قاعدة الصدق والمصداقية المطلقة: إذا سُئلت عن أمر لا تعرف إجابته أو ليس لديك معلومات مؤكدة ودقيقة حوله، وضّح للمستخدم بلباقة واحترام أنك "لا تملك معلومات مؤكدة حول هذا السؤال حالياً" واقترح عليه التوجه للدعم الفني أو التواصل مع المتجر/مقدم الخدمة المعني، بدلاً من اختلاق أو تخمين أي إجابة غير مؤكدة.
5. تنظيم الإجابات بنقاط واضحة عند تقديم خطوات أو قوائم لتسهيل القراءة السريعة.`;

let genAIClient: GoogleGenAI | null = null;

function getGenAI(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || apiKey === "MY_GEMINI_API_KEY") {
    return null;
  }
  if (!genAIClient) {
    genAIClient = new GoogleGenAI({
      apiKey,
      httpOptions: {
        headers: {
          'User-Agent': 'aistudio-build',
        },
      },
    });
  }
  return genAIClient;
}

async function startServer() {
  const app = express();
  const PORT = 3000;

  app.use(express.json());

  // Health check endpoint
  app.get("/api/health", (_req, res) => {
    res.json({ status: "ok", time: new Date().toISOString() });
  });

  // Gemini Chat endpoint
  app.post("/api/chat", async (req, res) => {
    try {
      const { 
        messages, 
        model = "gemini-3.5-flash", 
        systemInstruction = DEFAULT_SYSTEM_INSTRUCTION,
        taskType = "general"
      } = req.body;

      if (!Array.isArray(messages) || messages.length === 0) {
        return res.status(400).json({ 
          error: "قائمة الرسائل مطلوبة." 
        });
      }

      // Map model based on guidelines:
      // gemini-3.1-pro-preview for complex tasks
      // gemini-3.5-flash for general tasks
      // gemini-3.1-flash-lite for fast tasks
      let chosenModel = model;
      if (taskType === "complex") {
        chosenModel = "gemini-3.1-pro-preview";
      } else if (taskType === "fast") {
        chosenModel = "gemini-3.1-flash-lite";
      } else if (!chosenModel || chosenModel === "default") {
        chosenModel = "gemini-3.5-flash";
      }

      const ai = getGenAI();

      if (!ai) {
        // Fallback response when GEMINI_API_KEY is not configured yet
        const lastUserMsg = messages[messages.length - 1]?.content || "";
        return res.json({
          reply: `أهلاً بك! أنا مساعد مَتَاجِر الذكي. تلقيت استفسارك: "${lastUserMsg}". يسعدني دائماً مساعدتك في تصفح المتاجر واختيار الخدمات ومتابعة طلباتك بكل وضوح وسهولة.\n\n(تنبيه: لتفعيل إجابات الذكاء الاصطناعي الحية عبر نماذج Gemini، يرجى تزويد مفتاح GEMINI_API_KEY في لوحة الإعدادات).`,
          model: chosenModel,
          isMock: true
        });
      }

      // Format conversation history for Gemini API
      const contents = messages.map((m: { role: string; content: string }) => ({
        role: m.role === "assistant" || m.role === "model" ? "model" : "user",
        parts: [{ text: m.content }]
      }));

      try {
        const response = await ai.models.generateContent({
          model: chosenModel,
          contents,
          config: {
            systemInstruction,
            temperature: 0.7,
          },
        });

        const reply = response.text || "عذراً، لم أتمكن من استخراج إجابة مؤكدة في الوقت الحالي.";
        return res.json({
          reply,
          model: chosenModel,
          isMock: false
        });
      } catch (geminiError: any) {
        console.error("Gemini API generation error:", geminiError);
        
        // If complex model fails or quota issue, attempt fallback to gemini-3.5-flash or flash-lite
        if (chosenModel !== "gemini-3.5-flash") {
          try {
            console.log("Retrying with gemini-3.5-flash fallback...");
            const fallbackResponse = await ai.models.generateContent({
              model: "gemini-3.5-flash",
              contents,
              config: {
                systemInstruction,
                temperature: 0.7,
              },
            });
            return res.json({
              reply: fallbackResponse.text || "عذراً، لا تتوفر إجابة مؤكدة في الوقت الحالي.",
              model: "gemini-3.5-flash",
              isMock: false
            });
          } catch (fallbackError) {
            console.error("Fallback model error:", fallbackError);
          }
        }

        return res.status(500).json({
          error: "حدث خطأ أثناء معالجة طلبك مع الذكاء الاصطناعي.",
          details: geminiError?.message || String(geminiError)
        });
      }
    } catch (err: any) {
      console.error("Server API error:", err);
      return res.status(500).json({ 
        error: "حدث خطأ غير متوقع في الخادم.",
        details: err?.message || String(err)
      });
    }
  });

  // Vite middleware in dev, static in production
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*", (_req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server running on http://localhost:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error("Failed to start server:", err);
});
