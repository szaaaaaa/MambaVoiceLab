const {contextBridge, ipcRenderer} = require("electron");
contextBridge.exposeInMainWorld("cu", {
  onUpdate: fn => { ipcRenderer.on("cu:update", (_, data) => fn(data)); },
  sendAudio: (pcm, final, id, imported = false) => ipcRenderer.invoke("cu:audio", pcm, final, id, imported),
  startSpeech: id => ipcRenderer.invoke("cu:startSpeech", id),
  submit: text => ipcRenderer.invoke("cu:submit", text),
  stop: () => ipcRenderer.invoke("cu:stop"),
  stopAction: () => ipcRenderer.invoke("cu:spokenStop"),
  edit: () => ipcRenderer.invoke("cu:edit"),
  menu: () => ipcRenderer.invoke("cu:menu"),
  resize: height => ipcRenderer.send("cu:resize", height),
  restart: () => ipcRenderer.invoke("cu:restart"),
});
