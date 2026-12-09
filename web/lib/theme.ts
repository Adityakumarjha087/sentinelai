export type Theme = "light" | "dark";
export const THEME_KEY = "sentinelai-theme";

// Runs in <head> before first paint: a saved choice wins, otherwise the OS preference,
// so the page never flashes the other theme.
export const THEME_INIT_SCRIPT = `try{var t=localStorage.getItem("${THEME_KEY}");if(t!=="light"&&t!=="dark")t=window.matchMedia("(prefers-color-scheme: light)").matches?"light":"dark";document.documentElement.dataset.theme=t}catch(e){document.documentElement.dataset.theme="dark"}`;
