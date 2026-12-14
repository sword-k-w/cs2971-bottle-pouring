import { abilityAccessCtrl, common, Permissions, UIAbility, Want } from '@kit.AbilityKit';
import { AbilityConstant } from '@kit.AbilityKit';
import { hilog } from '@kit.PerformanceAnalysisKit';
import { window } from '@kit.ArkUI';
import { BusinessError } from '@kit.BasicServicesKit';

const DOMAIN = 0x0000;
const TAG = 'CylinderCamAbility';

const REQUIRED_PERMISSIONS: Array<Permissions> = [
  'ohos.permission.CAMERA'
];

export default class EntryAbility extends UIAbility {
  onCreate(want: Want, launchParam: AbilityConstant.LaunchParam): void {
    AppStorage.setOrCreate<common.UIAbilityContext>('abilityContext', this.context);
    AppStorage.setOrCreate<boolean>('cameraPermissionGranted', false);
    hilog.info(DOMAIN, TAG, 'EntryAbility onCreate');
  }

  onWindowStageCreate(windowStage: window.WindowStage): void {
    windowStage.getMainWindow((err: BusinessError, win: window.Window) => {
      if (err && err.code !== 0) {
        hilog.error(DOMAIN, TAG, `getMainWindow failed: ${err.code} ${err.message}`);
        return;
      }
      win.setWindowKeepScreenOn(true).catch((e: BusinessError) => {
        hilog.warn(DOMAIN, TAG, `setWindowKeepScreenOn failed: ${e.code} ${e.message}`);
      });
    });

    this.requestPermissions().then((granted: boolean) => {
      AppStorage.setOrCreate<boolean>('cameraPermissionGranted', granted);
      windowStage.loadContent('pages/Index', (err: BusinessError) => {
        if (err && err.code !== 0) {
          hilog.error(DOMAIN, TAG, `loadContent failed: ${err.code} ${err.message}`);
        }
      });
    });
  }

  private async requestPermissions(): Promise<boolean> {
    try {
      const atManager = abilityAccessCtrl.createAtManager();
      const result = await atManager.requestPermissionsFromUser(this.context, REQUIRED_PERMISSIONS);
      if (result.authResults.length > 0 && result.authResults[0] === 0) {
        return true;
      }
      hilog.warn(DOMAIN, TAG, `Camera permission denied: ${JSON.stringify(result.authResults)}`);
      return false;
    } catch (err) {
      const e = err as BusinessError;
      hilog.error(DOMAIN, TAG, `requestPermissionsFromUser failed: ${e.code} ${e.message}`);
      return false;
    }
  }
}
