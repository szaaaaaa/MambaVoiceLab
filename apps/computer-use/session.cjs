"use strict";

// Keep only the most recent task in memory. Never replay stored coordinates or text.
const clean = s => s.replace(/[\s，,。！!]/gu,"").replace(/[.]$/,"");
const opening = /^(?:请)?(?:帮我)?打开(?:一下)?(计算器|记事本|浏览器|(?:文件)?资源管理器)(.*)$/u;
const correction = /^(?:不对|不|错了|等等|等一下|算了)?(?:改成|改为|换成|应该是|是)(.+)$/u;
const digits = "零一二三四五六七八九";
function number(raw) {
  const s = raw.replace(/[〇两]/gu, c => c === "两" ? "二" : "零");
  if (/^\d{1,10}(?:\.\d{1,5})?$/.test(s)) return s;
  if (!/^[零一二三四五六七八九十百千万]+$/.test(s)) return;
  if (!/[十百千万]/.test(s)) return s.length <= 10 ? [...s].map(c=>digits.indexOf(c)).join("") : undefined;
  let sum = 0, section = 0, n = 0, last = 10000;
  for (const c of s) {
    if (digits.includes(c)) {
      if (n) return;
      n = digits.indexOf(c);
    } else if (c === "万") {
      if (sum || !(section+n)) return;
      sum = (section+n)*10000;
      section = n = 0;
      last = 10000;
    } else {
      const unit = {十:10,百:100,千:1000}[c];
      if (unit >= last || (!n && (unit !== 10 || section))) return;
      section += (n || 1)*unit;
      n = 0;
      last = unit;
    }
  }
  return String(sum+section+n);
}

function split(raw, autoPlan) {
  // A dictated payload can contain commas, "then", and even another command.
  if (/^(?:请)?(?:[在往]记事本[里中]?)?(?:输入|键入|写下|写入)/.test(raw)) return [raw];
  const match = raw.trim().replace(/[ \t]/g,"").match(opening);
  if (match && match[2] && /^[，,。]|^(?:然后|再|并|帮我|算一下|输入|计算\d)/.test(match[2])) {
    const rest = raw.slice(raw.indexOf(match[1])+match[1].length).replace(/^[，,。\s]*(?:然后|接着|并且|并|再)?[，,\s]*/,"");
    if (rest && !/^(?:不要|别|不对|取消|算了|吗|吗？|还是)/.test(rest)) return ["打开"+match[1], rest];
  }
  const parts = raw.split(/[，,。\s]*(?:然后|接着|再帮我)[，,\s]*/u);
  if (parts.length > 1 && parts.length <= 4 && parts.every(s=>autoPlan(s))) return parts;
  return [raw];
}

function launchPrefix(raw, autoPlan) {
  const match = raw.trim().match(opening);
  if (!match || /[？?]|不[要对]|算了|取消|别|改成|还是/.test(raw)) return;
  if (clean(match[2]) && !/^(?:帮我|然后|接着|再|并|算一下|输入|计算)/.test(clean(match[2]))) return;
  const plan = autoPlan("打开"+match[1]);
  if (plan?.action === "open") return plan;
}

function sameWindow(a,b) {
  return !!a && !!b && a.hwnd !== "0" && a.hwnd === b.hwnd && a.pid === b.pid && a.app === b.app;
}
const calc = value => ({decision:"execute",action:"calculate",target:"current",value});
function contextual(raw, state, last, autoPlan) {
  const s = clean(raw);
  const same = sameWindow(last?.state,state);
  const clarify = {decision:"clarify"};
  if (/^(?:把[它他]|关闭[它他]|关掉[它他]|把刚才的窗口)(?:关掉|关闭)?$/.test(s)) {
    return same && /^(?:calc|calculatorapp|calculator)$/.test(state.app) ? autoPlan("关闭计算器") : clarify;
  }
  if (/^(?:再来一次|再来一遍|再一次|继续|再来|接着来)$/.test(s)) {
    if (!same || !last.repeatable) return clarify;
    return last.plan;
  }
  if (/^(?:calc|calculatorapp|calculator)$/.test(state.app)) {
    const expr = s.replace(/^(?:请)?(?:帮我)?(?:再)?(?:算一下|算一算|算算|计算一下|计算|算|继续|接着)?/,"")
      .replace(/(?:是多少|等于多少|等于|等于几)[？?]?$/,"");
    const op = expr.match(/^(.*?)(乘以?|加上?|减去?|除以|[+\-×÷*/xX])(.+)$/u);
    if (op) {
      const a = op[1] ? number(op[1]) : "";
      const revised = op[3].match(/^(.+?)(?:不对|不|错了)?(?:改成|改为|换成|应该是)(.+)$/);
      const b = revised && number(revised[1]) != null ? number(revised[2]) : number(op[3]);
      const sign = ({乘:"*",加:"+",减:"-",除:"/","×":"*","÷":"/",x:"*",X:"*"})[op[2][0]] ?? op[2];
      return a != null && b != null ? calc(a+sign+b) : clarify;
    }
    const replace = expr.match(correction);
    if (replace) {
      const b = number(replace[1]);
      const head = same && last.plan.action === "calculate" && last.plan.value.match(/^(\d+(?:\.\d+)?[+*/-])/);
      return head && b != null ? calc(head[1]+b) : clarify;
    }
    const n = number(expr);
    if (n != null) return calc(n);
    if (!expr && s) return {decision:"ignore"};
  }
  const redirect = s.match(/^(?:不对|不|等一下|等等|错了)(?:改成|改为|换成)?(.+)$/);
  if (redirect) return autoPlan(redirect[1]) ?? clarify;
}
module.exports = {split, launchPrefix, contextual, sameWindow};
