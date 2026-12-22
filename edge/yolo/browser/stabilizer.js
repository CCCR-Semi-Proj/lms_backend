// 실시간 착석 판정 안정화 (최근 N프레임 다수결). Python stabilizer.py와 같은 규칙이다.
// 추론 오류·카메라 종료·권한 거부는 넣지 않는다. 그런 일이 생기거나 모델·설정이 바뀌면 reset()한다.

const STATES = ['present', 'absent'];

function checkWindow(window) {
  if (!Number.isInteger(window) || window < 1 || window % 2 === 0) throw new Error('window는 1 이상의 홀수여야 합니다.');
}

export function maxAddedDelayMs(window, intervalMs) {
  checkWindow(window);
  return Math.floor(window / 2) * intervalMs;
}

export class SeatStabilizer {
  constructor(window = 3) {
    checkWindow(window);
    this.window = window;
    this.history = [];
    this.state = null;
  }

  reset() {
    this.history = [];
    this.state = null;
  }

  update(frameState) {
    if (!STATES.includes(frameState)) throw new Error(`프레임 판정은 present 또는 absent여야 합니다: ${frameState}`);
    this.history.push(frameState);
    if (this.history.length > this.window) this.history.shift();
    if (this.state === null) {
      this.state = frameState;
    } else if (frameState !== this.state && this.history.filter((s) => s === frameState).length > Math.floor(this.window / 2)) {
      this.state = frameState;
    }
    return this.state;
  }
}
