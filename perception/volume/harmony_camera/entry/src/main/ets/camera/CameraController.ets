import { camera } from '@kit.CameraKit';
import { common } from '@kit.AbilityKit';
import { image } from '@kit.ImageKit';
import { hilog } from '@kit.PerformanceAnalysisKit';
import { BusinessError } from '@kit.BasicServicesKit';

const DOMAIN = 0x0000;
const TAG = 'CylinderCamCtrl';

export interface CameraInfo {
  index: number;
  cameraId: string;
  label: string;
  cameraType: number;
}

export interface ProfileInfo {
  index: number;
  width: number;
  height: number;
  megapixels: number;
}

export interface CaptureRequestParams {
  focusX: number | null;
  focusY: number | null;
  refocus: boolean;
  ev: number | null;
  quality: string;
  macro: boolean | null;
  zoom: number | null;
}

export interface CaptureOutput {
  jpeg: ArrayBuffer;
  width: number;
  height: number;
  captureMs: number;
  focusState: string;
  focusX: number;
  focusY: number;
  cameraLabel: string;
  macroEnabled: boolean;
  exposureBias: number;
  zoomRatio: number;
}

export interface ConfigUpdate {
  cameraIndex: number | null;
  profileIndex: number | null;
  preset: string | null;
  macro: boolean | null;
  ev: number | null;
  zoom: number | null;
  focusX: number | null;
  focusY: number | null;
  focusMode: string | null;
}

export interface CameraStatusSnapshot {
  ready: boolean;
  cameraIndex: number;
  cameraLabel: string;
  cameras: Array<CameraInfo>;
  profileIndex: number;
  width: number;
  height: number;
  previewWidth: number;
  previewHeight: number;
  profiles: Array<ProfileInfo>;
  macroSupported: boolean;
  macroEnabled: boolean;
  zoom: number;
  zoomMin: number;
  zoomMax: number;
  ev: number;
  evMin: number;
  evMax: number;
  focusMode: string;
  focusState: string;
  focusX: number;
  focusY: number;
  deviceDegree: number;
  pitchTiltDeg: number;
  rollDeg: number;
  lastCaptureMs: number;
  lastBytes: number;
  lastError: string;
}

interface PendingCapture {
  resolve: (buf: ArrayBuffer) => void;
  reject: (err: Error) => void;
  timerId: number;
}

interface PendingFocus {
  resolve: () => void;
  timerId: number;
}

function clamp(val: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, val));
}

function cameraTypeName(camType: camera.CameraType): string {
  if (camType === camera.CameraType.CAMERA_TYPE_WIDE_ANGLE) {
    return 'Rear Main (Wide)';
  }
  if (camType === camera.CameraType.CAMERA_TYPE_ULTRA_WIDE) {
    return 'Rear Ultra-Wide (Macro)';
  }
  if (camType === camera.CameraType.CAMERA_TYPE_TELEPHOTO) {
    return 'Rear Telephoto';
  }
  if (camType === camera.CameraType.CAMERA_TYPE_TRUE_DEPTH) {
    return 'Rear Depth';
  }
  return 'Rear Camera';
}

function focusStateName(state: camera.FocusState): string {
  if (state === camera.FocusState.FOCUS_STATE_SCAN) {
    return 'scanning';
  }
  if (state === camera.FocusState.FOCUS_STATE_FOCUSED) {
    return 'focused';
  }
  if (state === camera.FocusState.FOCUS_STATE_UNFOCUSED) {
    return 'unfocused';
  }
  return 'unknown';
}

export class CameraController {
  private context: common.UIAbilityContext | null = null;
  private surfaceId: string = '';
  private cameraManager: camera.CameraManager | null = null;
  private rearDevices: Array<camera.CameraDevice> = [];
  private cameraInfos: Array<CameraInfo> = [];
  private jpegProfiles: Array<camera.Profile> = [];
  private profileInfos: Array<ProfileInfo> = [];

  private cameraInput: camera.CameraInput | null = null;
  private previewOutput: camera.PreviewOutput | null = null;
  private photoOutput: camera.PhotoOutput | null = null;
  private photoSession: camera.PhotoSession | null = null;

  private activeCameraIndex: number = 0;
  private activeProfileIndex: number = 0;
  private previewWidthPx: number = 1440;
  private previewHeightPx: number = 1080;
  private ready: boolean = false;
  private busy: boolean = false;
  private macroSupported: boolean = false;
  private macroEnabled: boolean = false;
  private zoomMin: number = 1.0;
  private zoomMax: number = 1.0;
  private currentZoom: number = 1.0;
  private evMin: number = -2;
  private evMax: number = 2;
  private currentEv: number = 0;
  private focusModeName: string = 'continuous';
  private focusState: camera.FocusState = camera.FocusState.FOCUS_STATE_FOCUSED;
  // Default focus target is the geometric center of the 5-50 mL framing box (0.5, 0.5).
  private defaultFocusX: number = 0.5;
  private defaultFocusY: number = 0.5;

  private deviceDegree: number = 0;
  private pitchTiltDeg: number = 0;
  private rollDeg: number = 0;
  private lastCaptureMs: number = 0;
  private lastBytes: number = 0;
  private lastError: string = '';

  private pendingCapture: PendingCapture | null = null;
  private pendingFocus: PendingFocus | null = null;
  private onStateChanged: (() => void) | null = null;

  public setStateListener(listener: () => void): void {
    this.onStateChanged = listener;
  }

  private notifyUI(): void {
    if (this.onStateChanged !== null) {
      this.onStateChanged();
    }
  }

  public updateOrientation(deviceDegree: number, pitchTiltDeg: number, rollDeg: number): void {
    this.deviceDegree = deviceDegree;
    this.pitchTiltDeg = pitchTiltDeg;
    this.rollDeg = rollDeg;
  }

  public getStatus(): CameraStatusSnapshot {
    const camLabel = this.activeCameraIndex < this.cameraInfos.length
      ? this.cameraInfos[this.activeCameraIndex].label
      : 'None';
    const fallbackProf: ProfileInfo = { index: 0, width: 0, height: 0, megapixels: 0 };
    const prof = this.activeProfileIndex < this.profileInfos.length
      ? this.profileInfos[this.activeProfileIndex]
      : fallbackProf;

    return {
      ready: this.ready,
      cameraIndex: this.activeCameraIndex,
      cameraLabel: camLabel,
      cameras: this.cameraInfos,
      profileIndex: this.activeProfileIndex,
      width: prof.width,
      height: prof.height,
      previewWidth: this.previewWidthPx,
      previewHeight: this.previewHeightPx,
      profiles: this.profileInfos,
      macroSupported: this.macroSupported,
      macroEnabled: this.macroEnabled,
      zoom: Math.round(this.currentZoom * 100) / 100,
      zoomMin: Math.round(this.zoomMin * 100) / 100,
      zoomMax: Math.round(this.zoomMax * 100) / 100,
      ev: this.currentEv,
      evMin: this.evMin,
      evMax: this.evMax,
      focusMode: this.focusModeName,
      focusState: focusStateName(this.focusState),
      focusX: this.defaultFocusX,
      focusY: this.defaultFocusY,
      deviceDegree: this.deviceDegree,
      pitchTiltDeg: Math.round(this.pitchTiltDeg * 10) / 10,
      rollDeg: Math.round(this.rollDeg * 10) / 10,
      lastCaptureMs: this.lastCaptureMs,
      lastBytes: this.lastBytes,
      lastError: this.lastError
    };
  }

  public async init(context: common.UIAbilityContext, surfaceId: string): Promise<void> {
    this.context = context;
    this.surfaceId = surfaceId;
    this.cameraManager = camera.getCameraManager(context);
    const allCameras = this.cameraManager.getSupportedCameras();
    this.rearDevices = [];
    this.cameraInfos = [];
    for (let i = 0; i < allCameras.length; i++) {
      const dev = allCameras[i];
      if (dev.cameraPosition === camera.CameraPosition.CAMERA_POSITION_BACK) {
        const idx = this.rearDevices.length;
        this.rearDevices.push(dev);
        this.cameraInfos.push({
          index: idx,
          cameraId: dev.cameraId,
          label: `${idx}: ${cameraTypeName(dev.cameraType)}`,
          cameraType: dev.cameraType
        });
      }
    }
    if (this.rearDevices.length === 0) {
      this.lastError = 'No rear camera found';
      this.notifyUI();
      throw new Error(this.lastError);
    }
    await this.openCamera(0, null, 'auto_12mp');
  }

  public async release(): Promise<void> {
    this.ready = false;
    this.rejectPendingCapture('Camera released');
    this.resolvePendingFocus();

    if (this.photoSession !== null) {
      try {
        this.photoSession.off('focusStateChange');
      } catch (_e) {}
      try {
        await this.photoSession.stop();
      } catch (_e) {}
      try {
        await this.photoSession.release();
      } catch (_e) {}
      this.photoSession = null;
    }
    if (this.photoOutput !== null) {
      try {
        this.photoOutput.off('photoAvailable');
      } catch (_e) {}
      try {
        await this.photoOutput.release();
      } catch (_e) {}
      this.photoOutput = null;
    }
    if (this.previewOutput !== null) {
      try {
        await this.previewOutput.release();
      } catch (_e) {}
      this.previewOutput = null;
    }
    if (this.cameraInput !== null) {
      try {
        await this.cameraInput.close();
      } catch (_e) {}
      this.cameraInput = null;
    }
    this.notifyUI();
  }

  private pickProfileIndex(profiles: Array<camera.Profile>, preset: string): number {
    if (profiles.length === 0) {
      return 0;
    }
    // Prefer native 4:3 sensor aspect ratio (ratio ~ 1.333) for full FOV & clean scaling.
    const isFourThree = (p: camera.Profile): boolean => {
      const longSide = Math.max(p.size.width, p.size.height);
      const shortSide = Math.max(1, Math.min(p.size.width, p.size.height));
      return Math.abs(longSide / shortSide - 4.0 / 3.0) < 0.08;
    };

    let bestIdx = 0;
    if (preset === 'max') {
      let bestArea = -1;
      for (let i = 0; i < profiles.length; i++) {
        const area = profiles[i].size.width * profiles[i].size.height;
        if (area > bestArea) {
          bestArea = area;
          bestIdx = i;
        }
      }
      return bestIdx;
    }

    // auto_12mp targets native binned ~12 MP (<= 14 MP); fast_4mp targets ~4 MP (<= 5.5 MP).
    const maxPixels = preset === 'fast_4mp' ? 5500000 : 14000000;
    const minPixels = preset === 'fast_4mp' ? 2000000 : 6000000;
    let bestScore = -1;
    for (let i = 0; i < profiles.length; i++) {
      const area = profiles[i].size.width * profiles[i].size.height;
      const aspectBonus = isFourThree(profiles[i]) ? 100000000 : 0;
      if (area <= maxPixels && area >= minPixels) {
        const score = aspectBonus + area;
        if (score > bestScore) {
          bestScore = score;
          bestIdx = i;
        }
      }
    }
    if (bestScore >= 0) {
      return bestIdx;
    }
    // Fallback: largest <= maxPixels, else smallest available.
    let bestUnder = -1;
    let smallestArea = Number.MAX_SAFE_INTEGER;
    let smallestIdx = 0;
    for (let i = 0; i < profiles.length; i++) {
      const area = profiles[i].size.width * profiles[i].size.height;
      if (area < smallestArea) {
        smallestArea = area;
        smallestIdx = i;
      }
      if (area <= maxPixels && area > bestUnder) {
        bestUnder = area;
        bestIdx = i;
      }
    }
    return bestUnder >= 0 ? bestIdx : smallestIdx;
  }

  private pickPreviewProfile(
    previewProfiles: Array<camera.Profile>,
    photoProfile: camera.Profile
  ): camera.Profile {
    const targetRatio = photoProfile.size.width / Math.max(1, photoProfile.size.height);
    let best = previewProfiles[0];
    let bestScore = Number.MAX_SAFE_INTEGER;
    for (let i = 0; i < previewProfiles.length; i++) {
      const p = previewProfiles[i];
      const ratio = p.size.width / Math.max(1, p.size.height);
      const ratioDiff = Math.abs(ratio - targetRatio);
      const longSide = Math.max(p.size.width, p.size.height);
      const sizePenalty = Math.abs(longSide - 1440) / 1440.0;
      const score = ratioDiff * 10.0 + sizePenalty;
      if (score < bestScore) {
        bestScore = score;
        best = p;
      }
    }
    return best;
  }

  public async openCamera(
    cameraIndex: number,
    profileIndex: number | null,
    preset: string
  ): Promise<void> {
    if (this.cameraManager === null || this.surfaceId.length === 0) {
      throw new Error('CameraController not initialized');
    }
    const idx = clamp(cameraIndex, 0, this.rearDevices.length - 1);
    await this.release();

    try {
      const device = this.rearDevices[idx];
      const capability = this.cameraManager.getSupportedOutputCapability(
        device,
        camera.SceneMode.NORMAL_PHOTO
      );
      const allPhoto = capability.photoProfiles;
      this.jpegProfiles = [];
      this.profileInfos = [];
      for (let i = 0; i < allPhoto.length; i++) {
        if (allPhoto[i].format === camera.CameraFormat.CAMERA_FORMAT_JPEG) {
          const pIdx = this.jpegProfiles.length;
          this.jpegProfiles.push(allPhoto[i]);
          const mp = Math.round((allPhoto[i].size.width * allPhoto[i].size.height) / 100000) / 10;
          this.profileInfos.push({
            index: pIdx,
            width: allPhoto[i].size.width,
            height: allPhoto[i].size.height,
            megapixels: mp
          });
        }
      }
      if (this.jpegProfiles.length === 0) {
        for (let i = 0; i < allPhoto.length; i++) {
          const pIdx = this.jpegProfiles.length;
          this.jpegProfiles.push(allPhoto[i]);
          const mp = Math.round((allPhoto[i].size.width * allPhoto[i].size.height) / 100000) / 10;
          this.profileInfos.push({
            index: pIdx,
            width: allPhoto[i].size.width,
            height: allPhoto[i].size.height,
            megapixels: mp
          });
        }
      }

      const chosenProfIdx = profileIndex !== null
        ? clamp(profileIndex, 0, this.jpegProfiles.length - 1)
        : this.pickProfileIndex(this.jpegProfiles, preset);
      const photoProfile = this.jpegProfiles[chosenProfIdx];
      const previewProfile = this.pickPreviewProfile(capability.previewProfiles, photoProfile);
      this.previewWidthPx = previewProfile.size.width;
      this.previewHeightPx = previewProfile.size.height;

      this.cameraInput = this.cameraManager.createCameraInput(device);
      await this.cameraInput.open();

      this.previewOutput = this.cameraManager.createPreviewOutput(previewProfile, this.surfaceId);
      this.photoOutput = this.cameraManager.createPhotoOutput(photoProfile);
      this.registerPhotoCallback(this.photoOutput);

      this.photoSession = this.cameraManager.createSession(
        camera.SceneMode.NORMAL_PHOTO
      ) as camera.PhotoSession;
      this.photoSession.beginConfig();
      this.photoSession.addInput(this.cameraInput);
      this.photoSession.addOutput(this.previewOutput);
      this.photoSession.addOutput(this.photoOutput);
      await this.photoSession.commitConfig();
      await this.photoSession.start();

      this.activeCameraIndex = idx;
      this.activeProfileIndex = chosenProfIdx;

      this.photoSession.on('focusStateChange', (err: BusinessError, state: camera.FocusState) => {
        if (err && err.code !== 0) {
          return;
        }
        this.focusState = state;
        if (state === camera.FocusState.FOCUS_STATE_FOCUSED ||
          state === camera.FocusState.FOCUS_STATE_UNFOCUSED) {
          this.resolvePendingFocus();
        }
        this.notifyUI();
      });

      this.zoomMin = 1.0;
      this.zoomMax = 1.0;
      try {
        const zRange = this.photoSession.getZoomRatioRange();
        if (zRange.length >= 2) {
          this.zoomMin = zRange[0];
          this.zoomMax = zRange[1];
          this.currentZoom = clamp(this.currentZoom, this.zoomMin, this.zoomMax);
          this.photoSession.setZoomRatio(this.currentZoom);
        }
      } catch (_e) {}

      this.macroSupported = false;
      try {
        this.macroSupported = this.photoSession.isMacroSupported();
      } catch (_e) {
        this.macroSupported = false;
      }
      if (this.macroSupported && this.macroEnabled) {
        try {
          this.photoSession.enableMacro(true);
        } catch (_e) {
          this.macroEnabled = false;
        }
      } else {
        this.macroEnabled = false;
      }

      try {
        const range = this.photoSession.getExposureBiasRange();
        if (range.length >= 2) {
          this.evMin = range[0];
          this.evMax = range[1];
          this.currentEv = clamp(this.currentEv, this.evMin, this.evMax);
          this.photoSession.setExposureBias(this.currentEv);
        }
      } catch (_e) {}

      this.applyFocusModeAndPoint(this.focusModeName, this.defaultFocusX, this.defaultFocusY);

      this.ready = true;
      this.lastError = '';
      hilog.info(DOMAIN, TAG,
        `Camera ready: ${this.cameraInfos[idx].label} ${photoProfile.size.width}x${photoProfile.size.height}`);
      this.notifyUI();
    } catch (err) {
      const e = err as BusinessError;
      this.lastError = `Open camera failed (${e.code}): ${e.message}`;
      hilog.error(DOMAIN, TAG, this.lastError);
      this.ready = false;
      this.notifyUI();
      throw new Error(this.lastError);
    }
  }

  private registerPhotoCallback(photoOutput: camera.PhotoOutput): void {
    photoOutput.on('photoAvailable', (err: BusinessError, photo: camera.Photo) => {
      if (err && err.code !== 0) {
        this.rejectPendingCapture(`photoAvailable error ${err.code}: ${err.message}`);
        return;
      }
      if (!photo || !photo.main) {
        this.rejectPendingCapture('photoAvailable returned empty photo');
        return;
      }
      const mainImg: image.Image = photo.main;
      mainImg.getComponent(image.ComponentType.JPEG, (compErr: BusinessError, comp: image.Component) => {
        if (compErr && compErr.code !== 0) {
          this.safeReleasePhoto(mainImg, photo);
          this.rejectPendingCapture(`getComponent JPEG error ${compErr.code}: ${compErr.message}`);
          return;
        }
        if (!comp || !comp.byteBuffer) {
          this.safeReleasePhoto(mainImg, photo);
          this.rejectPendingCapture('JPEG byteBuffer is empty');
          return;
        }
        // Copy bytes before releasing native Image buffer so TCP send is memory-safe.
        const copied: ArrayBuffer = comp.byteBuffer.slice(0); // Modified due to ERROR: Structural typing is not supported (arkts-no-structural-typing)
        this.safeReleasePhoto(mainImg, photo);
        this.resolvePendingCapture(copied);
      });
    });
  }

  private safeReleasePhoto(mainImg: image.Image, photo: camera.Photo): void {
    try {
      mainImg.release();
    } catch (_e) {}
    try {
      photo.release();
    } catch (_e) {}
  }

  private resolvePendingCapture(buf: ArrayBuffer): void {
    if (this.pendingCapture !== null) {
      const p = this.pendingCapture;
      this.pendingCapture = null;
      clearTimeout(p.timerId);
      p.resolve(buf);
    }
  }

  private rejectPendingCapture(message: string): void {
    if (this.pendingCapture !== null) {
      const p = this.pendingCapture;
      this.pendingCapture = null;
      clearTimeout(p.timerId);
      p.reject(new Error(message));
    }
  }

  private resolvePendingFocus(): void {
    if (this.pendingFocus !== null) {
      const p = this.pendingFocus;
      this.pendingFocus = null;
      clearTimeout(p.timerId);
      p.resolve();
    }
  }

  private waitForFocus(timeoutMs: number): Promise<void> {
    this.resolvePendingFocus();
    return new Promise<void>((resolve) => {
      const timerId = setTimeout(() => {
        this.resolvePendingFocus();
      }, timeoutMs);
      this.pendingFocus = { resolve: resolve, timerId: timerId };
    });
  }

  /**
   * Convert upright-photo normalized coordinates (u: left->right, v: top->bottom)
   * into HarmonyOS Camera Kit sensor coordinates (native landscape, port on right).
   */
  private toSensorPoint(u: number, v: number): camera.Point {
    const x = clamp(u, 0.05, 0.95);
    const y = clamp(v, 0.05, 0.95);
    if (this.deviceDegree === 270) {
      return { x: x, y: y };
    }
    if (this.deviceDegree === 90) {
      return { x: 1.0 - x, y: 1.0 - y };
    }
    if (this.deviceDegree === 180) {
      return { x: 1.0 - y, y: x };
    }
    // Default 0 deg (upright portrait, charging port at bottom).
    return { x: y, y: 1.0 - x };
  }

  private applyFocusModeAndPoint(modeName: string, u: number, v: number): void {
    if (this.photoSession === null) {
      return;
    }
    let mode = camera.FocusMode.FOCUS_MODE_CONTINUOUS_AUTO;
    if (modeName === 'auto') {
      mode = camera.FocusMode.FOCUS_MODE_AUTO;
    } else if (modeName === 'locked') {
      mode = camera.FocusMode.FOCUS_MODE_LOCKED;
    }
    try {
      if (this.photoSession.isFocusModeSupported(mode)) {
        this.photoSession.setFocusMode(mode);
      }
      if (mode !== camera.FocusMode.FOCUS_MODE_LOCKED) {
        const pt = this.toSensorPoint(u, v);
        this.photoSession.setFocusPoint(pt);
        try {
          this.photoSession.setMeteringPoint(pt);
        } catch (_m) {}
      }
    } catch (err) {
      const e = err as BusinessError;
      hilog.warn(DOMAIN, TAG, `applyFocus failed (${e.code}): ${e.message}`);
    }
  }

  public async applyConfig(cfg: ConfigUpdate): Promise<CameraStatusSnapshot> {
    if (this.busy) {
      throw new Error('Camera is busy capturing');
    }
    if (cfg.ev !== null) {
      this.currentEv = clamp(cfg.ev, this.evMin, this.evMax);
    }
    if (cfg.zoom !== null) {
      this.currentZoom = clamp(cfg.zoom, this.zoomMin, this.zoomMax);
    }
    if (cfg.focusX !== null) {
      this.defaultFocusX = clamp(cfg.focusX, 0.05, 0.95);
    }
    if (cfg.focusY !== null) {
      this.defaultFocusY = clamp(cfg.focusY, 0.05, 0.95);
    }
    if (cfg.focusMode !== null &&
      (cfg.focusMode === 'continuous' || cfg.focusMode === 'auto' || cfg.focusMode === 'locked')) {
      this.focusModeName = cfg.focusMode;
    }

    const needReopen = (cfg.cameraIndex !== null && cfg.cameraIndex !== this.activeCameraIndex) ||
      (cfg.profileIndex !== null && cfg.profileIndex !== this.activeProfileIndex) ||
      cfg.preset !== null;

    if (needReopen) {
      if (cfg.macro !== null) {
        this.macroEnabled = cfg.macro;
      }
      const nextCam = cfg.cameraIndex !== null ? cfg.cameraIndex : this.activeCameraIndex;
      const nextProf = cfg.preset !== null ? null : (cfg.profileIndex !== null ? cfg.profileIndex : this.activeProfileIndex);
      await this.openCamera(nextCam, nextProf, cfg.preset !== null ? cfg.preset : 'auto_12mp');
      return this.getStatus();
    }

    if (this.photoSession !== null) {
      if (cfg.zoom !== null) {
        try {
          this.photoSession.setZoomRatio(this.currentZoom);
        } catch (err) {
          const e = err as BusinessError;
          hilog.warn(DOMAIN, TAG, `setZoomRatio failed (${e.code}): ${e.message}`);
        }
      }
      if (cfg.macro !== null && this.macroSupported) {
        try {
          this.photoSession.enableMacro(cfg.macro);
          this.macroEnabled = cfg.macro;
        } catch (err) {
          const e = err as BusinessError;
          hilog.warn(DOMAIN, TAG, `enableMacro failed (${e.code}): ${e.message}`);
        }
      }
      if (cfg.ev !== null) {
        try {
          this.photoSession.setExposureBias(this.currentEv);
        } catch (_e) {}
      }
      if (cfg.focusX !== null || cfg.focusY !== null || cfg.focusMode !== null) {
        this.applyFocusModeAndPoint(this.focusModeName, this.defaultFocusX, this.defaultFocusY);
      }
    }
    this.notifyUI();
    return this.getStatus();
  }

  public async triggerTapFocus(screenU: number, screenV: number, lockAfter: boolean = true): Promise<void> {
    if (this.photoSession === null || !this.ready || this.busy) {
      return;
    }
    this.defaultFocusX = clamp(screenU, 0.05, 0.95);
    this.defaultFocusY = clamp(screenV, 0.05, 0.95);
    this.focusState = camera.FocusState.FOCUS_STATE_SCAN;
    this.notifyUI();
    this.applyFocusModeAndPoint('auto', this.defaultFocusX, this.defaultFocusY);
    await this.waitForFocus(800);
    if (lockAfter) {
      // Keep focus locked on the tapped foreground object so AF won't drift back to background.
      this.focusModeName = 'locked';
      this.applyFocusModeAndPoint('locked', this.defaultFocusX, this.defaultFocusY);
    } else if (this.focusModeName === 'continuous') {
      this.applyFocusModeAndPoint('continuous', this.defaultFocusX, this.defaultFocusY);
    }
    this.notifyUI();
  }

  public async capture(params: CaptureRequestParams): Promise<CaptureOutput> {
    if (!this.ready || this.photoOutput === null || this.photoSession === null) {
      throw new Error('Camera is not ready');
    }
    if (this.busy) {
      throw new Error('Another capture is already in progress');
    }
    this.busy = true;
    const t0 = Date.now();
    const targetX = params.focusX !== null ? clamp(params.focusX, 0.05, 0.95) : this.defaultFocusX;
    const targetY = params.focusY !== null ? clamp(params.focusY, 0.05, 0.95) : this.defaultFocusY;
    const prevEv = this.currentEv;
    const prevMacro = this.macroEnabled;
    const prevZoom = this.currentZoom;
    const explicitFocus = params.focusX !== null || params.focusY !== null;

    try {
      if (params.zoom !== null) {
        const clampedZoom = clamp(params.zoom, this.zoomMin, this.zoomMax);
        if (Math.abs(clampedZoom - this.currentZoom) > 0.01) {
          try {
            this.photoSession.setZoomRatio(clampedZoom);
            this.currentZoom = clampedZoom;
          } catch (_e) {}
        }
      }
      if (params.macro !== null && this.macroSupported && params.macro !== this.macroEnabled) {
        try {
          this.photoSession.enableMacro(params.macro);
          this.macroEnabled = params.macro;
        } catch (_e) {}
      }
      if (params.ev !== null) {
        const clampedEv = clamp(params.ev, this.evMin, this.evMax);
        try {
          this.photoSession.setExposureBias(clampedEv);
          this.currentEv = clampedEv;
        } catch (_e) {}
      }

      if (params.refocus || explicitFocus) {
        this.focusState = camera.FocusState.FOCUS_STATE_SCAN;
        this.applyFocusModeAndPoint('auto', targetX, targetY);
        await this.waitForFocus(700);
      } else if (this.focusState === camera.FocusState.FOCUS_STATE_SCAN) {
        // Avoid snapping right in the middle of an ongoing AF scan.
        await this.waitForFocus(350);
      }

      let rotation = camera.ImageRotation.ROTATION_0;
      try {
        rotation = this.photoOutput.getPhotoRotation(this.deviceDegree);
      } catch (_e) {}

      const qualityLevel = params.quality === 'medium'
        ? camera.QualityLevel.QUALITY_LEVEL_MEDIUM
        : camera.QualityLevel.QUALITY_LEVEL_HIGH;

      const settings: camera.PhotoCaptureSetting = {
        quality: qualityLevel,
        rotation: rotation,
        mirror: false
      };

      const activeOutput = this.photoOutput;
      const jpegBuffer = await new Promise<ArrayBuffer>(
        (resolve: (value: ArrayBuffer) => void, reject: (reason: Error) => void) => {
          const timerId = setTimeout(() => {
            this.rejectPendingCapture('Capture timed out after 8000ms');
          }, 8000);
          this.pendingCapture = { resolve: resolve, reject: reject, timerId: timerId };
          activeOutput.capture(settings).catch((err: BusinessError) => {
            this.rejectPendingCapture(`capture() failed (${err.code}): ${err.message}`);
          });
        }
      );

      const elapsed = Date.now() - t0;
      this.lastCaptureMs = elapsed;
      this.lastBytes = jpegBuffer.byteLength;
      this.lastError = '';

      const prof = this.profileInfos[this.activeProfileIndex];
      const out: CaptureOutput = {
        jpeg: jpegBuffer,
        width: prof ? prof.width : 0,
        height: prof ? prof.height : 0,
        captureMs: elapsed,
        focusState: focusStateName(this.focusState),
        focusX: targetX,
        focusY: targetY,
        cameraLabel: this.cameraInfos[this.activeCameraIndex].label,
        macroEnabled: this.macroEnabled,
        exposureBias: this.currentEv,
        zoomRatio: this.currentZoom
      };
      return out;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.lastError = msg;
      throw new Error(msg);
    } finally {
      // Restore focus mode: lock without drifting if locked, or restore continuous AF on scale center.
      if (params.refocus || explicitFocus) {
        this.applyFocusModeAndPoint(this.focusModeName, this.defaultFocusX, this.defaultFocusY);
      }
      if (params.zoom !== null && Math.abs(this.currentZoom - prevZoom) > 0.01 && this.photoSession !== null) {
        try {
          this.photoSession.setZoomRatio(prevZoom);
          this.currentZoom = prevZoom;
        } catch (_e) {}
      }
      if (params.ev !== null && this.currentEv !== prevEv && this.photoSession !== null) {
        try {
          this.photoSession.setExposureBias(prevEv);
          this.currentEv = prevEv;
        } catch (_e) {}
      }
      if (params.macro !== null && this.macroEnabled !== prevMacro && this.photoSession !== null) {
        try {
          this.photoSession.enableMacro(prevMacro);
          this.macroEnabled = prevMacro;
        } catch (_e) {}
      }
      this.busy = false;
      this.notifyUI();
    }
  }
}
