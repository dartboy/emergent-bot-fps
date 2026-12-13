// HUD and crosshair, ported from scripts/ui/hud.gd and crosshair.gd.
// DOM overlay for text and bars; a 2D canvas for the crosshair and hitmarker.

import { clamp } from "./math";

export interface HudState {
  health: number;
  maxHealth: number;
  mag: number;
  magSize: number;
  reserve: number;
  reloading: boolean;
  reloadProgress: number;
  dead: boolean;
  respawnIn: number;
  /** Spread cone (degrees) and vertical FOV (radians) for the crosshair gap. */
  spreadDeg: number;
  vfov: number;
  ads: number;
  hideCrosshair: boolean;
}

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

export class Hud {
  private ammo = $("ammo");
  private reserve = $("reserve");
  private reloadBar = $("reload-bar");
  private reloadFill = $("reload-fill");
  private healthFill = $("health-fill");
  private healthText = $("health-text");
  private vignette = $("vignette");
  private dead = $("dead");
  private debug = $("debug");
  private rec = $("rec");
  private toast = $("toast");
  private cross = $<HTMLCanvasElement>("crosshair");
  private ctx = this.cross.getContext("2d")!;
  private vignetteA = 0;
  private hitT = 0;
  private hitLife = 0.22;
  private hitColor = "#fff";
  private toastT = 0;

  damaged(amount: number) {
    this.vignetteA = Math.min(this.vignetteA + amount / 60, 0.6);
  }

  hit(headshot: boolean, killed: boolean) {
    this.hitLife = killed ? 0.4 : 0.22;
    this.hitT = this.hitLife;
    this.hitColor = killed ? "#ff4040" : headshot ? "#ffd84a" : "#ffffff";
  }

  showToast(text: string, seconds = 1.6) {
    this.toast.textContent = text;
    this.toast.style.opacity = "1";
    this.toastT = seconds;
  }

  setRecording(on: boolean) {
    this.rec.style.display = on ? "block" : "none";
  }

  setDebug(text: string | null) {
    this.debug.style.display = text === null ? "none" : "block";
    if (text !== null) this.debug.textContent = text;
  }

  update(dt: number, s: HudState) {
    this.ammo.textContent = String(s.mag);
    this.ammo.classList.toggle("low", s.mag <= s.magSize * 0.25);
    this.reserve.textContent = String(s.reserve);
    this.reloadBar.style.display = s.reloading ? "block" : "none";
    this.reloadFill.style.width = `${clamp(s.reloadProgress, 0, 1) * 100}%`;
    const hp = clamp(s.health / s.maxHealth, 0, 1);
    this.healthFill.style.width = `${hp * 100}%`;
    this.healthFill.classList.toggle("low", hp <= 0.3);
    this.healthText.textContent = String(Math.ceil(s.health));
    this.vignetteA = Math.max(0, this.vignetteA - 0.8 * dt);
    this.vignette.style.opacity = String(this.vignetteA);
    this.dead.style.display = s.dead ? "flex" : "none";
    if (s.dead) this.dead.querySelector("small")!.textContent = `respawning in ${s.respawnIn.toFixed(1)} s`;
    if (this.toastT > 0) {
      this.toastT -= dt;
      if (this.toastT <= 0) this.toast.style.opacity = "0";
    }
    this.hitT = Math.max(0, this.hitT - dt);
    this.drawCrosshair(s);
  }

  private drawCrosshair(s: HudState) {
    const c = this.cross;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.round(c.clientWidth * dpr), h = Math.round(c.clientHeight * dpr);
    if (c.width !== w || c.height !== h) {
      c.width = w;
      c.height = h;
    }
    const g = this.ctx;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, c.clientWidth, c.clientHeight);
    const cx = c.clientWidth / 2, cy = c.clientHeight / 2;
    const vh = c.clientHeight;
    g.lineCap = "butt";
    const alpha = s.hideCrosshair || s.dead ? 0 : 1 - s.ads;
    if (alpha > 0.01) {
      const spread = (s.spreadDeg * Math.PI) / 180;
      const gap = Math.max(3, (Math.tan(spread / 2) / Math.tan(s.vfov / 2)) * vh / 2);
      const len = 8;
      g.globalAlpha = alpha;
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        g.strokeStyle = "rgba(0,0,0,0.6)";
        g.lineWidth = 4;
        this.line(cx + dx * gap, cy + dy * gap, cx + dx * (gap + len), cy + dy * (gap + len));
        g.strokeStyle = "#fff";
        g.lineWidth = 2;
        this.line(cx + dx * gap, cy + dy * gap, cx + dx * (gap + len), cy + dy * (gap + len));
      }
    }
    if (!s.dead) {
      g.globalAlpha = 1;
      g.fillStyle = "rgba(0,0,0,0.6)";
      g.fillRect(cx - 2, cy - 2, 4, 4);
      g.fillStyle = "#fff";
      g.fillRect(cx - 1, cy - 1, 2, 2);
    }
    if (this.hitT > 0) {
      const t = this.hitT / this.hitLife;
      g.globalAlpha = t;
      g.strokeStyle = this.hitColor;
      g.lineWidth = 2;
      const a = 6, b = 13;
      for (const [dx, dy] of [[1, 1], [-1, 1], [1, -1], [-1, -1]]) this.line(cx + dx * a, cy + dy * a, cx + dx * b, cy + dy * b);
    }
    g.globalAlpha = 1;
  }

  private line(x0: number, y0: number, x1: number, y1: number) {
    this.ctx.beginPath();
    this.ctx.moveTo(x0, y0);
    this.ctx.lineTo(x1, y1);
    this.ctx.stroke();
  }
}
