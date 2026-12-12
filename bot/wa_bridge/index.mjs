import http from "node:http";
import makeWASocket, {
  DisconnectReason,
  fetchLatestBaileysVersion,
  jidNormalizedUser,
  useMultiFileAuthState,
} from "@whiskeysockets/baileys";
import pino from "pino";
import qrcode from "qrcode-terminal";

const BRIDGE_PORT = Number(process.env.WA_BRIDGE_PORT || 3001);
const BOT_API_URL = (process.env.BOT_API_URL || "http://127.0.0.1:8001").replace(/\/$/, "");

// Baileys 6.7 occasionally rejects internally inside sendRetryRequest/assertSessions
// on background peer-sync frames; keep the bridge alive rather than crashing Node.
process.on("unhandledRejection", (err) => {
  console.warn("[WA BRIDGE] Ignored unhandledRejection:", err?.message || err);
});
process.on("uncaughtException", (err) => {
  console.warn("[WA BRIDGE] Caught uncaughtException:", err?.message || err);
});

let sock = null;
let isConnected = false;
let ownBareJid = "";
const botSentIds = new Set();
const seenIncomingIds = new Set();
const phoneToJid = new Map();
let lastIncomingJid = "";

function trackId(set, id) {
  if (!id) return;
  set.add(id);
  if (set.size > 500) {
    const first = set.values().next().value;
    set.delete(first);
  }
}

async function resolveTargetJid(raw) {
  const trimmed = String(raw || "").trim();
  if (trimmed.includes("@")) return trimmed;

  const digits = trimmed.replace(/\D/g, "");
  if (!digits) throw new Error("Invalid recipient phone number");

  if (phoneToJid.has(digits)) {
    return phoneToJid.get(digits);
  }

  if (sock && isConnected) {
    try {
      const results = await sock.onWhatsApp(digits);
      const match = Array.isArray(results) ? results.find((r) => r?.exists) : null;
      if (match?.jid) {
        phoneToJid.set(digits, match.jid);
        return match.jid;
      }
    } catch (err) {
      console.warn("[WA BRIDGE] onWhatsApp lookup failed:", err.message);
    }
  }

  return `${digits}@s.whatsapp.net`;
}

async function sendText(to, body, fallbackJid = "") {
  if (!sock || !isConnected) {
    throw new Error("WhatsApp bridge is not connected yet. Scan the QR code first.");
  }
  const primaryJid = await resolveTargetJid(to);
  try {
    const res = await sock.sendMessage(primaryJid, { text: body });
    const msgId = res?.key?.id || `local-${Date.now()}`;
    trackId(botSentIds, msgId);
    return { status: "sent", to: primaryJid, message_id: msgId };
  } catch (err) {
    const retryJid = fallbackJid || lastIncomingJid;
    if (retryJid && retryJid !== primaryJid) {
      console.warn(`[WA BRIDGE] Primary send to ${primaryJid} failed (${err.message}); retrying ${retryJid}`);
      const res = await sock.sendMessage(retryJid, { text: body });
      const msgId = res?.key?.id || `local-${Date.now()}`;
      trackId(botSentIds, msgId);
      return { status: "sent", to: retryJid, message_id: msgId };
    }
    throw err;
  }
}

async function startWhatsApp() {
  const { state, saveCreds } = await useMultiFileAuthState("./auth_info");
  const { version } = await fetchLatestBaileysVersion();

  sock = makeWASocket({
    version,
    auth: state,
    logger: pino({ level: "silent" }),
    printQRInTerminal: false,
    markOnlineOnConnect: false,
    syncFullHistory: false,
    maxMsgRetryCount: 0,
    shouldSyncHistoryMessage: () => false,
    shouldIgnoreJid: (jid) =>
      !jid ||
      jid === "status@broadcast" ||
      jid.endsWith("@g.us") ||
      jid.endsWith("@newsletter") ||
      jid.endsWith("@broadcast"),
    getMessage: async () => undefined,
  });

  sock.ev.on("creds.update", saveCreds);

  sock.ev.on("connection.update", (update) => {
    const { connection, lastDisconnect, qr } = update;
    if (qr) {
      console.log("\n=== SCAN THIS QR CODE IN WHATSAPP (Linked Devices -> Link a Device) ===");
      qrcode.generate(qr, { small: true });
    }
    if (connection === "open") {
      isConnected = true;
      ownBareJid = sock.user?.id ? jidNormalizedUser(sock.user.id) : "";
      console.log(`[WA BRIDGE] Connected as ${ownBareJid}`);
    } else if (connection === "close") {
      isConnected = false;
      const statusCode = lastDisconnect?.error?.output?.statusCode;
      const loggedOut = statusCode === DisconnectReason.loggedOut;
      console.log(`[WA BRIDGE] Connection closed (code=${statusCode}, loggedOut=${loggedOut})`);
      if (!loggedOut) {
        setTimeout(() => {
          startWhatsApp().catch((err) => console.error("[WA BRIDGE] Reconnect error:", err));
        }, 3000);
      } else {
        console.log("[WA BRIDGE] Logged out. Delete bot/wa_bridge/auth_info and restart to re-scan QR.");
      }
    }
  });

  sock.ev.on("messages.upsert", async ({ messages, type }) => {
    if (type !== "notify") return;

    for (const msg of messages) {
      const msgId = msg.key?.id;
      const remoteJid = msg.key?.remoteJid || "";
      if (!remoteJid || remoteJid === "status@broadcast" || remoteJid.endsWith("@g.us")) {
        continue;
      }
      if (msgId && (botSentIds.has(msgId) || seenIncomingIds.has(msgId))) {
        continue;
      }

      const normalizedRemote = jidNormalizedUser(remoteJid);
      const isSelfChat = Boolean(ownBareJid) && normalizedRemote === ownBareJid;
      if (msg.key?.fromMe && !isSelfChat) {
        // Never auto-reply to outgoing personal chats with other contacts
        continue;
      }

      const text = (
        msg.message?.conversation ||
        msg.message?.extendedTextMessage?.text ||
        ""
      ).trim();
      if (!text) continue;

      if (msgId) trackId(seenIncomingIds, msgId);
      lastIncomingJid = remoteJid;
      const senderDigits = normalizedRemote.split("@")[0];
      if (senderDigits) phoneToJid.set(senderDigits, remoteJid);
      if (msg.key?.remoteJidAlt) {
        const altDigits = jidNormalizedUser(msg.key.remoteJidAlt).split("@")[0];
        if (altDigits) phoneToJid.set(altDigits, remoteJid);
      }
      console.log(`[WA IN] from=${remoteJid} text=${JSON.stringify(text)}`);

      try {
        const resp = await fetch(`${BOT_API_URL}/whatsapp/bridge-incoming`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            sender_jid: remoteJid,
            from_phone: senderDigits,
            body: text,
            message_id: msgId || "",
          }),
        });
        if (!resp.ok) {
          console.error(`[WA BRIDGE] Bot API error ${resp.status}: ${await resp.text()}`);
          continue;
        }
        const data = await resp.json();
        if (data.reply) {
          const sent = await sendText(remoteJid, data.reply);
          console.log(`[WA OUT] to=${remoteJid} id=${sent.message_id}`);
        }
      } catch (err) {
        console.error("[WA BRIDGE] Failed forwarding message to Python bot:", err.message);
      }
    }
  });
}

function readJsonBody(req) {
  return new Promise((resolve, reject) => {
    let raw = "";
    req.on("data", (chunk) => {
      raw += chunk;
    });
    req.on("end", () => {
      try {
        resolve(raw ? JSON.parse(raw) : {});
      } catch (e) {
        reject(e);
      }
    });
    req.on("error", reject);
  });
}

const server = http.createServer(async (req, res) => {
  res.setHeader("Content-Type", "application/json");
  if (req.method === "GET" && req.url === "/health") {
    res.writeHead(200);
    res.end(JSON.stringify({ status: "ok", connected: isConnected, bot_jid: ownBareJid }));
    return;
  }
  if (req.method === "POST" && req.url === "/send") {
    try {
      const { to, body, fallback_jid: fallbackJid } = await readJsonBody(req);
      if (!to || !body) {
        res.writeHead(400);
        res.end(JSON.stringify({ error: "Both 'to' and 'body' are required" }));
        return;
      }
      const result = await sendText(to, body, fallbackJid || "");
      res.writeHead(200);
      res.end(JSON.stringify(result));
    } catch (err) {
      res.writeHead(502);
      res.end(JSON.stringify({ error: err.message }));
    }
    return;
  }
  res.writeHead(404);
  res.end(JSON.stringify({ error: "Not found" }));
});

server.listen(BRIDGE_PORT, "127.0.0.1", () => {
  console.log(`[WA BRIDGE] HTTP server listening on http://127.0.0.1:${BRIDGE_PORT}`);
  startWhatsApp().catch((err) => {
    console.error("[WA BRIDGE] Startup error:", err);
    process.exit(1);
  });
});
