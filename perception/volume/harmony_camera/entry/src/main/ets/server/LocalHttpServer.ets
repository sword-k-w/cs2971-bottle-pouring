import { socket } from '@kit.NetworkKit';
import { hilog } from '@kit.PerformanceAnalysisKit';
import { BusinessError } from '@kit.BasicServicesKit';
import {
  CameraController,
  CaptureRequestParams,
  ConfigUpdate
} from '../camera/CameraController';

const DOMAIN = 0x0000;
const TAG = 'CylinderCamHTTP';
const SEND_CHUNK_BYTES = 65536;

interface ParsedRequest {
  method: string;
  path: string;
  query: Map<string, string>;
}

interface ErrorBody {
  error: string;
}

function bytesToAscii(bytes: Uint8Array): string {
  let out = '';
  for (let i = 0; i < bytes.length; i++) {
    out += String.fromCharCode(bytes[i]);
  }
  return out;
}

function utf8ToBuffer(text: string): ArrayBuffer {
  const bytes: Array<number> = [];
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    if (code < 0x80) {
      bytes.push(code);
    } else if (code < 0x800) {
      bytes.push(0xc0 | (code >> 6));
      bytes.push(0x80 | (code & 0x3f));
    } else {
      bytes.push(0xe0 | (code >> 12));
      bytes.push(0x80 | ((code >> 6) & 0x3f));
      bytes.push(0x80 | (code & 0x3f));
    }
  }
  const arr = new Uint8Array(bytes.length);
  for (let i = 0; i < bytes.length; i++) {
    arr[i] = bytes[i];
  }
  return arr.buffer;
}

function parseQuery(rawQuery: string): Map<string, string> {
  const map = new Map<string, string>();
  if (rawQuery.length === 0) {
    return map;
  }
  const parts = rawQuery.split('&');
  for (let i = 0; i < parts.length; i++) {
    const part = parts[i];
    if (part.length === 0) {
      continue;
    }
    const eq = part.indexOf('=');
    if (eq < 0) {
      map.set(decodeURIComponent(part), '');
    } else {
      const k = decodeURIComponent(part.slice(0, eq));
      const v = decodeURIComponent(part.slice(eq + 1));
      map.set(k, v);
    }
  }
  return map;
}

function parseHttpHeader(headerText: string): ParsedRequest | null {
  const lineEnd = headerText.indexOf('\r\n');
  const firstLine = lineEnd >= 0 ? headerText.slice(0, lineEnd) : headerText;
  const parts = firstLine.trim().split(' ');
  if (parts.length < 2) {
    return null;
  }
  const method = parts[0].toUpperCase();
  const rawTarget = parts[1];
  const qIdx = rawTarget.indexOf('?');
  const path = qIdx >= 0 ? rawTarget.slice(0, qIdx) : rawTarget;
  const rawQuery = qIdx >= 0 ? rawTarget.slice(qIdx + 1) : '';
  return {
    method: method,
    path: path,
    query: parseQuery(rawQuery)
  };
}

function parseOptFloat(query: Map<string, string>, key: string): number | null {
  const raw = query.get(key);
  if (raw === undefined || raw.length === 0) {
    return null;
  }
  const val = Number(raw);
  return Number.isFinite(val) ? val : null;
}

function parseOptInt(query: Map<string, string>, key: string): number | null {
  const val = parseOptFloat(query, key);
  return val !== null ? Math.round(val) : null;
}

function parseOptBool(query: Map<string, string>, key: string): boolean | null {
  const raw = query.get(key);
  if (raw === undefined || raw.length === 0) {
    return null;
  }
  const lower = raw.toLowerCase();
  if (lower === '1' || lower === 'true' || lower === 'on' || lower === 'yes') {
    return true;
  }
  if (lower === '0' || lower === 'false' || lower === 'off' || lower === 'no') {
    return false;
  }
  return null;
}

export class LocalHttpServer {
  private server: socket.TCPSocketServer | null = null;
  private activeClients: Map<number, socket.TCPSocketConnection> = new Map<number, socket.TCPSocketConnection>();
  private controller: CameraController;
  private port: number;
  private authToken: string = '';
  private listening: boolean = false;
  private onStatusChange: ((text: string) => void) | null = null;

  constructor(controller: CameraController, port: number = 8445, authToken: string = '') {
    this.controller = controller;
    this.port = port;
    this.authToken = authToken;
  }

  public setAuthToken(token: string): void {
    this.authToken = token;
  }

  public getAuthToken(): string {
    return this.authToken;
  }

  public setStatusListener(listener: (text: string) => void): void {
    this.onStatusChange = listener;
  }

  public isListening(): boolean {
    return this.listening;
  }

  public getPort(): number {
    return this.port;
  }

  public async start(): Promise<void> {
    if (this.listening) {
      return;
    }
    this.server = socket.constructTCPSocketServerInstance();
    this.server.on('connect', (conn: socket.TCPSocketConnection) => {
      this.handleConnection(conn);
    });
    const addr: socket.NetAddress = {
      address: '0.0.0.0',
      port: this.port,
      family: 1
    };
    await this.server.listen(addr);
    this.listening = true;
    const msg = `HTTP listening on 0.0.0.0:${this.port}`;
    hilog.info(DOMAIN, TAG, msg);
    if (this.onStatusChange !== null) {
      this.onStatusChange(msg);
    }
  }

  public async stop(): Promise<void> {
    this.listening = false;
    this.activeClients.forEach((client: socket.TCPSocketConnection) => {
      try {
        client.off('message');
        client.off('close');
        client.off('error');
        client.close().catch(() => {});
      } catch (_e) {}
    });
    this.activeClients.clear();
    if (this.server !== null) {
      try {
        this.server.off('connect');
      } catch (_e) {}
      try {
        await this.server.close();
      } catch (_e) {}
      this.server = null;
    }
  }

  private handleConnection(conn: socket.TCPSocketConnection): void {
    // Keep a strong reference while active so HarmonyOS runtime does not GC the socket early.
    this.activeClients.set(conn.clientId, conn);
    let accumulated = '';
    let handled = false;

    const cleanup = (): void => {
      this.activeClients.delete(conn.clientId);
      try {
        conn.off('message');
      } catch (_e) {}
      try {
        conn.off('close');
      } catch (_e) {}
      try {
        conn.off('error');
      } catch (_e) {}
    };

    conn.on('error', () => {
      cleanup();
    });

    conn.on('close', () => {
      cleanup();
    });

    conn.on('message', (value: socket.SocketMessageInfo) => {
      if (handled) {
        return;
      }
      const chunk = bytesToAscii(new Uint8Array(value.message));
      accumulated += chunk;
      const headerEnd = accumulated.indexOf('\r\n\r\n');
      if (headerEnd < 0 && accumulated.length < 8192) {
        return;
      }
      handled = true;
      const headerText = headerEnd >= 0 ? accumulated.slice(0, headerEnd) : accumulated;
      const req = parseHttpHeader(headerText);
      this.dispatch(conn, req).finally(() => {
        cleanup();
        conn.close().catch(() => {});
      });
    });
  }

  private async sendRaw(
    conn: socket.TCPSocketConnection,
    statusLine: string,
    contentType: string,
    body: ArrayBuffer,
    extraHeaders: Array<string>
  ): Promise<void> {
    let header = `HTTP/1.1 ${statusLine}\r\n`;
    header += `Content-Type: ${contentType}\r\n`;
    header += `Content-Length: ${body.byteLength}\r\n`;
    header += 'Cache-Control: no-store\r\n';
    header += 'Connection: close\r\n';
    for (let i = 0; i < extraHeaders.length; i++) {
      header += `${extraHeaders[i]}\r\n`;
    }
    header += '\r\n';

    await conn.send({ data: utf8ToBuffer(header) });
    const bytes = new Uint8Array(body);
    for (let offset = 0; offset < bytes.length; offset += SEND_CHUNK_BYTES) {
      const end = Math.min(bytes.length, offset + SEND_CHUNK_BYTES);
      const slice = bytes.slice(offset, end).buffer;
      await conn.send({ data: slice });
    }
  }

  private async sendJson(
    conn: socket.TCPSocketConnection,
    statusLine: string,
    jsonText: string
  ): Promise<void> {
    await this.sendRaw(
      conn,
      statusLine,
      'application/json; charset=utf-8',
      utf8ToBuffer(jsonText),
      []
    );
  }

  private async dispatch(
    conn: socket.TCPSocketConnection,
    req: ParsedRequest | null
  ): Promise<void> {
    if (req === null) {
      await this.sendJson(conn, '400 Bad Request', '{"error":"Malformed HTTP request"}');
      return;
    }

    if (this.authToken.length > 0) {
      const provided = req.query.get('token');
      if (provided === undefined || provided !== this.authToken) {
        const forbiddenBody: ErrorBody = { error: 'Forbidden: invalid or missing token' };
        await this.sendJson(conn, '403 Forbidden', JSON.stringify(forbiddenBody));
        return;
      }
    }

    try {
      if (req.path === '/status' || req.path === '/') {
        const snap = this.controller.getStatus();
        await this.sendJson(conn, '200 OK', JSON.stringify(snap));
        return;
      }

      if (req.path === '/config') {
        const presetVal = req.query.get('preset');
        const focusModeVal = req.query.get('focus_mode');
        const cfg: ConfigUpdate = {
          cameraIndex: parseOptInt(req.query, 'camera'),
          profileIndex: parseOptInt(req.query, 'profile'),
          preset: presetVal !== undefined ? presetVal : null,
          macro: parseOptBool(req.query, 'macro'),
          ev: parseOptFloat(req.query, 'ev'),
          zoom: parseOptFloat(req.query, 'zoom'),
          focusX: parseOptFloat(req.query, 'focus_x'),
          focusY: parseOptFloat(req.query, 'focus_y'),
          focusMode: focusModeVal !== undefined ? focusModeVal : null
        };
        const snap = await this.controller.applyConfig(cfg);
        await this.sendJson(conn, '200 OK', JSON.stringify(snap));
        return;
      }

      if (req.path === '/capture') {
        const qMode = req.query.get('quality');
        const params: CaptureRequestParams = {
          focusX: parseOptFloat(req.query, 'focus_x'),
          focusY: parseOptFloat(req.query, 'focus_y'),
          refocus: parseOptBool(req.query, 'refocus') === true,
          ev: parseOptFloat(req.query, 'ev'),
          quality: qMode !== undefined ? qMode : 'high',
          macro: parseOptBool(req.query, 'macro'),
          zoom: parseOptFloat(req.query, 'zoom')
        };
        const shot = await this.controller.capture(params);
        const headers: Array<string> = [
          `X-Capture-Ms: ${shot.captureMs}`,
          `X-Resolution: ${shot.width}x${shot.height}`,
          `X-Focus-State: ${shot.focusState}`,
          `X-Focus-Point: ${shot.focusX.toFixed(3)},${shot.focusY.toFixed(3)}`,
          `X-Camera: ${shot.cameraLabel}`,
          `X-Macro: ${shot.macroEnabled ? '1' : '0'}`,
          `X-Zoom: ${shot.zoomRatio.toFixed(2)}`,
          `X-EV: ${shot.exposureBias.toFixed(2)}`
        ];
        await this.sendRaw(conn, '200 OK', 'image/jpeg', shot.jpeg, headers);
        return;
      }

      const notFoundBody: ErrorBody = { error: 'Not found' };
      await this.sendJson(conn, '404 Not Found', JSON.stringify(notFoundBody));
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      hilog.error(DOMAIN, TAG, `HTTP ${req.path} failed: ${msg}`);
      const errBody: ErrorBody = { error: msg };
      await this.sendJson(conn, '503 Service Unavailable', JSON.stringify(errBody));
    }
  }
}
