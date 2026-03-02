/**
 * apiClient.js
 * =============
 * Save to: src/lib/apiClient.js in your Lovable project
 *
 * Lovable env vars (Settings -> Environment Variables):
 *   VITE_API_URL = https://api.yourdomain.com
 *   VITE_API_KEY = your-api-key-from-.env-file
 *
 * Usage in any component:
 *   import { chat, chatStream, checkHealth } from "@/lib/apiClient"
 */

const BASE = import.meta.env.VITE_API_URL?.replace(/\/$/, "")
const KEY  = import.meta.env.VITE_API_KEY

const H = {
  "Content-Type":  "application/json",
  "Authorization": `Bearer ${KEY}`,
}


// ─────────────────────────────────────────────
// chat() — Single response (await for full reply)
// ─────────────────────────────────────────────

/**
 * @param {string} userMessage
 * @param {object} options
 *   systemPrompt {string}    - instructions / persona for the model
 *   history      {array}     - previous messages for multi-turn chat
 *   maxTokens    {number}    - default 512
 *   temperature  {number}    - 0 = focused, 1 = creative
 * @returns {Promise<string>} the model's reply
 */
export async function chat(userMessage, options = {}) {
  const {
    systemPrompt = null,
    history      = [],
    maxTokens    = 512,
    temperature  = 0.7,
  } = options

  const res = await fetch(`${BASE}/chat`, {
    method:  "POST",
    headers: H,
    body: JSON.stringify({
      messages:      [...history, { role: "user", content: userMessage }],
      max_tokens:    maxTokens,
      temperature,
      system_prompt: systemPrompt,
    }),
  })

  if (!res.ok) throw new Error(`API ${res.status}: ${await res.text()}`)
  return (await res.json()).response
}


// ─────────────────────────────────────────────
// chatStream() — Token by token streaming
// Text appears as it generates (like ChatGPT)
// ─────────────────────────────────────────────

/**
 * @example
 *   for await (const token of chatStream("Hello!")) {
 *     setText(prev => prev + token)
 *   }
 */
export async function* chatStream(userMessage, options = {}) {
  const {
    systemPrompt = null,
    history      = [],
    maxTokens    = 512,
    temperature  = 0.7,
  } = options

  const res = await fetch(`${BASE}/chat`, {
    method:  "POST",
    headers: H,
    body: JSON.stringify({
      messages:      [...history, { role: "user", content: userMessage }],
      max_tokens:    maxTokens,
      temperature,
      system_prompt: systemPrompt,
      stream:        true,
    }),
  })

  if (!res.ok) throw new Error(`Stream error: ${res.status}`)

  const reader  = res.body.getReader()
  const decoder = new TextDecoder()
  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    yield decoder.decode(value, { stream: true })
  }
}


// ─────────────────────────────────────────────
// checkHealth() — Check server is alive
// ─────────────────────────────────────────────

export async function checkHealth() {
  try {
    const res  = await fetch(`${BASE}/health`, { headers: H })
    const data = await res.json()
    return {
      ok:     res.ok && data.status === "ok",
      gpu:    data.gpu,
      vram:   `${data.vram_used_gb}GB / ${data.vram_total_gb}GB`,
      uptime: data.uptime_s,
    }
  } catch (e) {
    return { ok: false, error: e.message }
  }
}


// ─────────────────────────────────────────────
// Complete React chat component
// Copy this into a new .jsx file in Lovable
// ─────────────────────────────────────────────

/*
import { useState, useRef, useEffect } from "react"
import { chatStream, checkHealth } from "@/lib/apiClient"

export default function Chat() {
  const [msgs,    setMsgs]    = useState([])
  const [input,   setInput]   = useState("")
  const [loading, setLoading] = useState(false)
  const [status,  setStatus]  = useState(null)
  const bottomRef = useRef(null)

  useEffect(() => { checkHealth().then(setStatus) }, [])
  useEffect(() => { bottomRef.current?.scrollIntoView({ behavior: "smooth" }) }, [msgs])

  async function send() {
    if (!input.trim() || loading) return
    const userMsg = input.trim()
    setInput("")
    setLoading(true)
    setMsgs(prev => [...prev, { role: "user", content: userMsg }])

    let full = ""
    setMsgs(prev => [...prev, { role: "assistant", content: "..." }])

    try {
      for await (const token of chatStream(userMsg, {
        systemPrompt: "You are a helpful course creation assistant.",
        history: msgs,
      })) {
        full += token
        setMsgs(prev => [...prev.slice(0, -1), { role: "assistant", content: full }])
      }
    } catch(e) {
      setMsgs(prev => [...prev.slice(0, -1), { role: "assistant", content: `Error: ${e.message}` }])
    } finally {
      setLoading(false)
    }
  }

  return (
    <div style={{ maxWidth: 640, margin: "40px auto", padding: 20 }}>
      {status && (
        <div style={{ fontSize: 12, marginBottom: 12, color: status.ok ? "green" : "red" }}>
          {status.ok ? `Connected — ${status.gpu} (${status.vram})` : `Offline: ${status.error}`}
        </div>
      )}
      <div style={{ height: 480, overflowY: "auto", border: "1px solid #ddd", borderRadius: 8, padding: 16, marginBottom: 12 }}>
        {msgs.map((m, i) => (
          <div key={i} style={{ marginBottom: 12, textAlign: m.role === "user" ? "right" : "left" }}>
            <span style={{
              display: "inline-block", padding: "8px 14px", borderRadius: 16,
              background: m.role === "user" ? "#0070f3" : "#f0f0f0",
              color: m.role === "user" ? "white" : "black",
              maxWidth: "80%", whiteSpace: "pre-wrap",
            }}>
              {m.content}
            </span>
          </div>
        ))}
        <div ref={bottomRef} />
      </div>
      <div style={{ display: "flex", gap: 8 }}>
        <input
          value={input}
          onChange={e => setInput(e.target.value)}
          onKeyDown={e => e.key === "Enter" && send()}
          placeholder="Ask the model to create a course..."
          style={{ flex: 1, padding: "10px 14px", borderRadius: 8, border: "1px solid #ddd" }}
        />
        <button
          onClick={send}
          disabled={loading || !input.trim()}
          style={{ padding: "10px 20px", borderRadius: 8, background: "#0070f3", color: "white", border: "none" }}
        >
          {loading ? "..." : "Send"}
        </button>
      </div>
    </div>
  )
}
*/
