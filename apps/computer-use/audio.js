// Forward 32 ms mono blocks. Leave the output buffer at its default silence.
class MicInput extends AudioWorkletProcessor {
  block = new Float32Array(512);
  offset = 0;

  process([input]) {
    const mono = input[0];
    if (!mono) return true;
    for (const sample of mono) {
      this.block[this.offset++] = sample;
      if (this.offset === this.block.length) {
        this.port.postMessage(this.block, [this.block.buffer]);
        this.block = new Float32Array(512);
        this.offset = 0;
      }
    }
    return true;
  }
}

registerProcessor("mic-input", MicInput);
