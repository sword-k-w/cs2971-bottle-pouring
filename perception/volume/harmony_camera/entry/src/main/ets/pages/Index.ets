import { common } from '@kit.AbilityKit';
import { preferences } from '@kit.ArkData';
import { connection } from '@kit.NetworkKit';
import { sensor } from '@kit.SensorServiceKit';
import { hilog } from '@kit.PerformanceAnalysisKit';
import { BusinessError } from '@kit.BasicServicesKit';
import {
  CameraController,
  CameraStatusSnapshot,
  CaptureRequestParams,
  ConfigUpdate
} from '../camera/CameraController';
import { LocalHttpServer } from '../server/LocalHttpServer';

const DOMAIN = 0x0000;
const TAG = 'CylinderCamUI';
const OVERLOOKING_Z_THRESHOLD = 8.5;
const TOKEN_ALPHABET = '23456789abcdefghjkmnpqrstuvwxyz';
const TOKEN_LENGTH = 6;
const PREFS_NAME = 'cylinder_cam_prefs';
const PREFS_TOKEN_KEY = 'auth_token';

function generateAuthToken(): string {
  let out = '';
  for (let i = 0; i < TOKEN_LENGTH; i++) {
    const idx = Math.floor(Math.random() * TOKEN_ALPHABET.length);
    out += TOKEN_ALPHABET.charAt(idx);
  }
  return out;
}

function isValidToken(token: string): boolean {
  if (token.length !== TOKEN_LENGTH) {
    return false;
  }
  for (let i = 0; i < token.length; i++) {
    if (TOKEN_ALPHABET.indexOf(token.charAt(i)) < 0) {
      return false;
    }
  }
  return true;
}

function extractIpv4FromNet(netHandle: connection.NetHandle): string {
  try {
    const props: connection.ConnectionProperties = connection.getConnectionPropertiesSync(netHandle);
    if (props && props.linkAddresses) {
      for (let i = 0; i < props.linkAddresses.length; i++) {
        const ip = props.linkAddresses[i].address.address;
        if (ip && ip.length > 0 && ip.indexOf(':') < 0 && ip !== '127.0.0.1') {
          return ip;
        }
      }
    }
  } catch (_e) {}
  return '';
}

function detectLocalIpv4(): string {
  try {
    const nets: Array<connection.NetHandle> = connection.getAllNetsSync();
    for (let i = 0; i < nets.length; i++) {
      try {
        const caps: connection.NetCapabilities = connection.getNetCapabilitiesSync(nets[i]);
        if (caps && caps.bearerTypes && caps.bearerTypes.includes(connection.NetBearType.BEARER_WIFI)) {
          const wifiIp = extractIpv4FromNet(nets[i]);
          if (wifiIp.length > 0) {
            return wifiIp;
          }
        }
      } catch (_e) {}
    }
  } catch (_e) {}
  try {
    const defNet: connection.NetHandle = connection.getDefaultNetSync();
    if (defNet && defNet.netId !== 0) {
      const defIp = extractIpv4FromNet(defNet);
      if (defIp.length > 0) {
        return defIp;
      }
    }
  } catch (_e) {}
  return '127.0.0.1';
}

function computeDeviceDegree(gx: number, gy: number): number {
  let deg = Math.atan2(-gx, gy) * (180.0 / Math.PI);
  if (deg < 0) {
    deg += 360.0;
  }
  const rounded = Math.round(deg);
  if (rounded >= 315 || rounded < 45) {
    return 0;
  }
  if (rounded >= 45 && rounded < 135) {
    return 90;
  }
  if (rounded >= 135 && rounded < 225) {
    return 180;
  }
  return 270;
}

@Entry
@Component
struct Index {
  private xComponentController: XComponentController = new XComponentController();
  private controller: CameraController = new CameraController();
  private httpServer: LocalHttpServer = new LocalHttpServer(this.controller, 8445);
  private surfaceId: string = '';
  private previewWidth: number = 1;
  private previewHeight: number = 1;
  private lastValidDegree: number = 0;

  @State statusText: string = 'Starting Camera Kit...';
  @State serverText: string = 'Starting HTTP :8445...';
  @State wifiIp: string = '127.0.0.1';
  @State authToken: string = '';
  @State showToken: boolean = false;
  @State cameraLabel: string = 'Rear Camera';
  @State resText: string = '-';
  @State previewAspectRatio: number = 0.75;
  @State focusMode: string = 'continuous';
  @State focusState: string = 'focused';
  @State macroSupported: boolean = false;
  @State macroEnabled: boolean = false;
  @State zoomValue: number = 1.0;
  @State zoomMin: number = 1.0;
  @State zoomMax: number = 1.0;
  @State evValue: number = 0;
  @State pitchDeg: number = 0;
  @State rollDeg: number = 0;
  @State deviceDegree: number = 0;
  @State showFocusBox: boolean = false;
  @State focusBoxX: number = 0.5;
  @State focusBoxY: number = 0.5;
  @State lastShotText: string = 'Waiting for /capture';
  @State cameraCount: number = 1;
  @State currentCamIdx: number = 0;
  @State currentPreset: string = 'auto_12mp';

  private loadOrCreateToken(): string {
    const ctx = AppStorage.get<common.UIAbilityContext>('abilityContext');
    if (ctx !== undefined) {
      try {
        const options: preferences.Options = { name: PREFS_NAME };
        const pref: preferences.Preferences = preferences.getPreferencesSync(ctx, options);
        const saved = pref.getSync(PREFS_TOKEN_KEY, '') as string;
        if (isValidToken(saved)) {
          return saved;
        }
        const fresh = generateAuthToken();
        pref.putSync(PREFS_TOKEN_KEY, fresh);
        pref.flush((_err: BusinessError) => {});
        return fresh;
      } catch (err) {
        const e = err as BusinessError;
        hilog.warn(DOMAIN, TAG, `Preferences unavailable (${e.code}): ${e.message}`);
      }
    }
    return generateAuthToken();
  }

  private refreshNetworkDisplay(): void {
    this.wifiIp = detectLocalIpv4();
    const port = this.httpServer.getPort();
    this.serverText = this.showToken
      ? `Wi-Fi ${this.wifiIp}:${port} · Token: ${this.authToken}`
      : `Wi-Fi ${this.wifiIp}:${port}`;
  }

  aboutToAppear(): void {
    this.authToken = this.loadOrCreateToken();
    this.httpServer.setAuthToken(this.authToken);
    hilog.info(DOMAIN, TAG, 'CylinderCam auth token: %{public}s', this.authToken);
    this.controller.setStateListener(() => {
      this.syncFromController();
    });
    this.httpServer.setStatusListener((_msg: string) => {
      this.refreshNetworkDisplay();
    });
    this.startGravitySensor();
    this.httpServer.start().catch((err: BusinessError) => {
      this.serverText = `HTTP failed (${err.code}): ${err.message}`;
    });
  }

  aboutToDisappear(): void {
    this.stopGravitySensor();
    this.httpServer.stop().catch(() => {});
    this.controller.release().catch(() => {});
  }

  private syncFromController(): void {
    const snap: CameraStatusSnapshot = this.controller.getStatus();
    this.cameraLabel = snap.cameraLabel;
    this.cameraCount = snap.cameras.length;
    this.currentCamIdx = snap.cameraIndex;
    this.resText = snap.width > 0 ? `${snap.width}x${snap.height}` : '-';
    if (snap.previewWidth > 0 && snap.previewHeight > 0) {
      const shortSide = Math.min(snap.previewWidth, snap.previewHeight);
      const longSide = Math.max(snap.previewWidth, snap.previewHeight);
      this.previewAspectRatio = shortSide / longSide;
    }
    this.focusMode = snap.focusMode;
    this.focusState = snap.focusState;
    this.macroSupported = snap.macroSupported;
    this.macroEnabled = snap.macroEnabled;
    this.zoomValue = snap.zoom;
    this.zoomMin = snap.zoomMin;
    this.zoomMax = snap.zoomMax;
    this.evValue = snap.ev;
    if (snap.lastError.length > 0) {
      this.statusText = `Error: ${snap.lastError}`;
    } else if (snap.ready) {
      this.statusText = 'Ready — tap cylinder to focus & lock';
    }
    if (snap.lastBytes > 0) {
      const kb = Math.round(snap.lastBytes / 1024);
      this.lastShotText = `Last: ${kb} KB in ${snap.lastCaptureMs} ms`;
    }
  }

  private startGravitySensor(): void {
    try {
      sensor.on(sensor.SensorId.GRAVITY, (data: sensor.GravityResponse) => {
        const norm = Math.sqrt(data.x * data.x + data.y * data.y + data.z * data.z);
        if (norm < 1.0) {
          return;
        }
        // Optical axis is phone Z axis; pitchTiltDeg == 0 means phone is vertical (parallel to cylinder).
        const sinPitch = Math.max(-1.0, Math.min(1.0, data.z / norm));
        const pitch = Math.asin(sinPitch) * (180.0 / Math.PI);

        let deg = this.lastValidDegree;
        if (Math.abs(data.z) <= OVERLOOKING_Z_THRESHOLD) {
          deg = computeDeviceDegree(data.x, data.y);
          this.lastValidDegree = deg;
        }

        let roll = 0;
        if (deg === 0 || deg === 180) {
          roll = Math.atan2(data.x, Math.abs(data.y)) * (180.0 / Math.PI);
        } else {
          roll = Math.atan2(data.y, Math.abs(data.x)) * (180.0 / Math.PI);
        }

        this.pitchDeg = Math.round(pitch * 10) / 10;
        this.rollDeg = Math.round(roll * 10) / 10;
        this.deviceDegree = deg;
        this.controller.updateOrientation(deg, pitch, roll);
      }, { interval: 100000000 });
    } catch (err) {
      const e = err as BusinessError;
      hilog.warn(DOMAIN, TAG, `Gravity sensor unavailable (${e.code}): ${e.message}`);
    }
  }

  private stopGravitySensor(): void {
    try {
      sensor.off(sensor.SensorId.GRAVITY);
    } catch (_e) {}
  }

  private async initCameraIfReady(): Promise<void> {
    if (this.surfaceId.length === 0) {
      return;
    }
    const ctx = AppStorage.get<common.UIAbilityContext>('abilityContext');
    if (ctx === undefined) {
      this.statusText = 'Waiting for AbilityContext...';
      return;
    }
    try {
      await this.controller.init(ctx, this.surfaceId);
      this.syncFromController();
    } catch (err) {
      this.statusText = err instanceof Error ? err.message : String(err);
    }
  }

  private emptyConfig(): ConfigUpdate {
    return {
      cameraIndex: null,
      profileIndex: null,
      preset: null,
      macro: null,
      ev: null,
      zoom: null,
      focusX: null,
      focusY: null,
      focusMode: null
    };
  }

  private cycleZoomOrLens(): void {
    // On HarmonyOS logical multi-camera, zoomRatio < 1.0 switches to the physical Ultra-Wide lens.
    // Put Ultra-Wide right after 1.0x so one tap jumps straight to 0.6x UW.
    const steps: Array<number> = [1.0];
    if (this.zoomMin < 0.95) {
      steps.push(this.zoomMin);
    }
    if (this.zoomMax >= 2.0) {
      steps.push(2.0);
    }
    if (this.zoomMax >= 3.0) {
      steps.push(3.0);
    }

    if (steps.length > 1) {
      let curIdx = 0;
      let bestDiff = 999.0;
      for (let i = 0; i < steps.length; i++) {
        const diff = Math.abs(steps[i] - this.zoomValue);
        if (diff < bestDiff) {
          bestDiff = diff;
          curIdx = i;
        }
      }
      const nextZoom = steps[(curIdx + 1) % steps.length];
      const cfg = this.emptyConfig();
      cfg.zoom = nextZoom;
      this.controller.applyConfig(cfg).catch(() => {});
      return;
    }

    if (this.cameraCount > 1) {
      const cfg = this.emptyConfig();
      cfg.cameraIndex = (this.currentCamIdx + 1) % this.cameraCount;
      cfg.preset = this.currentPreset;
      this.controller.applyConfig(cfg).catch(() => {});
    }
  }

  private cyclePreset(): void {
    const next = this.currentPreset === 'auto_12mp'
      ? 'fast_4mp'
      : (this.currentPreset === 'fast_4mp' ? 'max' : 'auto_12mp');
    this.currentPreset = next;
    const cfg = this.emptyConfig();
    cfg.preset = next;
    this.controller.applyConfig(cfg).catch(() => {});
  }

  private toggleMacro(): void {
    if (!this.macroSupported) {
      return;
    }
    const cfg = this.emptyConfig();
    cfg.macro = !this.macroEnabled;
    this.controller.applyConfig(cfg).catch(() => {});
  }

  private toggleFocusLock(): void {
    const cfg = this.emptyConfig();
    if (this.focusMode === 'locked') {
      cfg.focusMode = 'continuous';
      cfg.focusX = 0.5;
      cfg.focusY = 0.5;
      this.showFocusBox = false;
    } else {
      cfg.focusMode = 'locked';
    }
    this.controller.applyConfig(cfg).catch(() => {});
  }

  private stepEv(delta: number): void {
    const nextEv = Math.round((this.evValue + delta) * 10) / 10;
    const cfg = this.emptyConfig();
    cfg.ev = nextEv;
    this.controller.applyConfig(cfg).catch(() => {});
  }

  private takeTestShot(): void {
    const params: CaptureRequestParams = {
      focusX: null,
      focusY: null,
      refocus: false,
      ev: null,
      quality: 'high',
      macro: null,
      zoom: null
    };
    this.controller.capture(params).catch(() => {});
  }

  private levelColor(): string {
    const absPitch = Math.abs(this.pitchDeg);
    if (absPitch <= 2.5) {
      return '#3FB950';
    }
    if (absPitch <= 6.0) {
      return '#D29922';
    }
    return '#F85149';
  }

  private focusBoxColor(): string {
    if (this.focusState === 'scanning') {
      return '#FFD700';
    }
    if (this.focusState === 'unfocused') {
      return '#F85149';
    }
    return '#3FB950';
  }

  private zoomButtonText(): string {
    if (this.zoomMin < 0.95 && Math.abs(this.zoomValue - this.zoomMin) < 0.05) {
      return `${this.zoomValue.toFixed(1)}x UW`;
    }
    return `${this.zoomValue.toFixed(1)}x`;
  }

  private isLandscape(): boolean {
    return this.deviceDegree === 90 || this.deviceDegree === 270;
  }

  private isUpsideDown(): boolean {
    return this.deviceDegree === 180;
  }

  build() {
    Column() {
      // Top status & IMU level bar
      Column({ space: 3 }) {
        Row() {
          Text(this.statusText)
            .fontSize(12)
            .fontWeight(FontWeight.Medium)
            .fontColor('#FFFFFF')
            .maxLines(1)
            .textOverflow({ overflow: TextOverflow.Ellipsis })
            .layoutWeight(1)
          Text(`Tilt ${this.pitchDeg.toFixed(1)}° | Roll ${this.rollDeg.toFixed(1)}°`)
            .fontSize(12)
            .fontWeight(FontWeight.Bold)
            .fontColor(this.levelColor())
        }
        .width('100%')

        Row() {
          Text(`${this.resText} · ${this.zoomButtonText()} · ${this.deviceDegree}°`)
            .fontSize(11)
            .fontColor('#CCCCCC')
            .layoutWeight(1)
          Text(this.lastShotText)
            .fontSize(11)
            .fontColor('#8BE9FD')
        }
        .width('100%')

        Row() {
          Text(this.serverText)
            .fontSize(11)
            .fontWeight(FontWeight.Medium)
            .fontColor('#FFD700')
            .layoutWeight(1)
            .onClick(() => {
              this.showToken = false;
              this.refreshNetworkDisplay();
            })
            .gesture(
              LongPressGesture().onAction(() => {
                this.showToken = !this.showToken;
                this.refreshNetworkDisplay();
              })
            )
          Text(`AF: ${this.focusMode} (${this.focusState})`)
            .fontSize(10)
            .fontColor(this.focusMode === 'locked' ? '#3FB950' : '#A0A0A0')
        }
        .width('100%')
      }
      .width('100%')
      .padding({ left: 12, right: 12, top: 6, bottom: 6 })
      .backgroundColor('#161B22')

      // Outer letterbox area: centers the true 4:3 preview without vertical stretching
      Stack({ alignContent: Alignment.Center }) {
        Stack({ alignContent: Alignment.Center }) {
          XComponent({
            id: 'cylinderCameraPreview',
            type: XComponentType.SURFACE,
            controller: this.xComponentController
          })
            .width('100%')
            .height('100%')
            // Counter-rotate by 180 deg when the root Column is rotated 180 deg (upside-down),
            // so the live camera preview remains aligned upright with the physical world.
            .rotate({
              x: 0,
              y: 0,
              z: 1,
              angle: this.isUpsideDown() ? 180 : 0,
              centerX: '50%',
              centerY: '50%'
            })
            .onLoad(() => {
              this.surfaceId = this.xComponentController.getXComponentSurfaceId();
              this.initCameraIfReady();
            })

          // 5-50 mL scale framing guide (adapts portrait vs landscape automatically)
          Column() {
            Text('50 mL')
              .fontSize(10)
              .fontColor('#50FA7B')
              .margin({ top: 4 })
            Blank()
            Text('+ 27.5 mL')
              .fontSize(11)
              .fontWeight(FontWeight.Bold)
              .fontColor('#FFD700')
            Blank()
            Text('5 mL')
              .fontSize(10)
              .fontColor('#50FA7B')
              .margin({ bottom: 4 })
          }
          .width(this.isLandscape() ? '56%' : '42%')
          .height(this.isLandscape() ? '42%' : '56%')
          .border({ width: 1.5, color: '#8850FA7B', style: BorderStyle.Dashed })
          .borderRadius(6)
          .hitTestBehavior(HitTestMode.None)

          // Visual tap-to-focus & AF-lock reticle
          if (this.showFocusBox) {
            Column() {
              Text(this.focusMode === 'locked' ? 'LOCK' : 'AF')
                .fontSize(9)
                .fontWeight(FontWeight.Bold)
                .fontColor(this.focusBoxColor())
            }
            .width(58)
            .height(58)
            .justifyContent(FlexAlign.End)
            .padding({ bottom: 2 })
            .border({ width: 2, color: this.focusBoxColor() })
            .borderRadius(4)
            .position({
              x: `${Math.round(this.focusBoxX * 100)}%`,
              y: `${Math.round(this.focusBoxY * 100)}%`
            })
            .markAnchor({ x: 29, y: 29 })
            .hitTestBehavior(HitTestMode.None)
          }
        }
        .width('100%')
        .aspectRatio(this.previewAspectRatio)
        .constraintSize({ maxHeight: '100%' })
        .onAreaChange((_oldVal: Area, newVal: Area) => {
          const w = Number(newVal.width);
          const h = Number(newVal.height);
          if (w > 0 && h > 0) {
            this.previewWidth = w;
            this.previewHeight = h;
          }
        })
        .onClick((event: ClickEvent) => {
          if (this.previewWidth > 0 && this.previewHeight > 0) {
            // Coordinates are in the visually upright Stack frame (both at 0 deg and 180 deg).
            const vx = Math.max(0.05, Math.min(0.95, event.x / this.previewWidth));
            const vy = Math.max(0.05, Math.min(0.95, event.y / this.previewHeight));
            this.focusBoxX = vx;
            this.focusBoxY = vy;
            this.showFocusBox = true;

            let u = vx;
            let v = vy;
            if (this.deviceDegree === 270) {
              u = vy;
              v = 1.0 - vx;
            } else if (this.deviceDegree === 90) {
              u = 1.0 - vy;
              v = vx;
            }
            // Tap-to-focus focuses on the tapped foreground object and locks AF so it stays there.
            this.controller.triggerTapFocus(u, v, true).catch(() => {});
          }
        })
      }
      .width('100%')
      .layoutWeight(1)
      .backgroundColor('#000000')

      // Bottom quick controls (auto-wrapping Flex so all buttons stay visible on narrow screens)
      Flex({ wrap: FlexWrap.Wrap, justifyContent: FlexAlign.Center, alignItems: ItemAlign.Center }) {
        Button(this.zoomButtonText())
          .fontSize(12)
          .height(34)
          .padding({ left: 10, right: 10 })
          .margin(3)
          .backgroundColor(this.zoomValue < 0.95 ? '#238636' : '#21262D')
          .fontColor('#FFFFFF')
          .onClick(() => this.cycleZoomOrLens())

        Button(this.currentPreset === 'auto_12mp' ? '12MP' : (this.currentPreset === 'fast_4mp' ? '4MP' : 'Max'))
          .fontSize(12)
          .height(34)
          .padding({ left: 10, right: 10 })
          .margin(3)
          .backgroundColor('#21262D')
          .fontColor('#FFFFFF')
          .onClick(() => this.cyclePreset())

        if (this.macroSupported) {
          Button(this.macroEnabled ? 'Macro ON' : 'Macro OFF')
            .fontSize(12)
            .height(34)
            .padding({ left: 10, right: 10 })
            .margin(3)
            .backgroundColor(this.macroEnabled ? '#238636' : '#21262D')
            .fontColor('#FFFFFF')
            .onClick(() => this.toggleMacro())
        }

        Button(this.focusMode === 'locked' ? 'AF: Lock' : 'AF: Cont')
          .fontSize(12)
          .height(34)
          .padding({ left: 10, right: 10 })
          .margin(3)
          .backgroundColor(this.focusMode === 'locked' ? '#9E6A03' : '#21262D')
          .fontColor('#FFFFFF')
          .onClick(() => this.toggleFocusLock())

        Button(`EV ${this.evValue >= 0 ? '+' : ''}${this.evValue.toFixed(1)}`)
          .fontSize(12)
          .height(34)
          .padding({ left: 10, right: 10 })
          .margin(3)
          .backgroundColor('#21262D')
          .fontColor('#FFFFFF')
          .onClick(() => this.stepEv(this.evValue <= -1.0 ? 1.5 : -0.5))

        Button('Test')
          .fontSize(12)
          .height(34)
          .padding({ left: 12, right: 12 })
          .margin(3)
          .backgroundColor('#1F6FEB')
          .fontColor('#FFFFFF')
          .onClick(() => this.takeTestShot())
      }
      .width('100%')
      .padding({ left: 8, right: 8, top: 6, bottom: 10 })
      .backgroundColor('#161B22')
    }
    .width('100%')
    .height('100%')
    .backgroundColor('#0D1117')
    .rotate({
      x: 0,
      y: 0,
      z: 1,
      angle: this.isUpsideDown() ? 180 : 0,
      centerX: '50%',
      centerY: '50%'
    })
  }
}
