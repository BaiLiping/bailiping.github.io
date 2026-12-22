(() => {
  const commands = [];
  const radioAPI = new EventTarget();
  let interval,
    count = 0,
    frequency = 2412,
    rate = 80000000,
    online = true,
    open = false,
    send;
  const encoder = new TextEncoder();
  const reply = (message) => send(encoder.encode(message + '\n'));
  const crc = (bytes) => {
    let c = 0xffffffff;
    for (const b of bytes) {
      c ^= b;
      for (let j = 0; j < 8; j++) c = (c >>> 1) ^ (c & 1 ? 0xedb88320 : 0);
    }
    return (c ^ 0xffffffff) >>> 0;
  };
  const makeFrame = (n) => {
    const bytes = new Uint8Array(32 + n),
      d = new DataView(bytes.buffer);
    bytes.set(encoder.encode('SPC1'));
    d.setUint32(4, count, true);
    d.setBigUint64(8, BigInt(count * rate * 0.02), true);
    d.setUint32(16, n, true);
    d.setUint16(20, 1, true);
    bytes[22] = 8;
    bytes[23] = 44;
    bytes[26] = Math.log2(n);
    bytes[27] = 2;
    for (let i = 0; i < n; i++) {
      const x = ((n / 2 - i + n) % n) / n;
      const shape = 1 / (1 + Math.exp((Math.abs(x - 0.47) - 0.13) * 120));
      bytes[28 + i] = Math.max(
        1,
        Math.round(9 + shape * (70 + 11 * Math.sin(13 * x + count * 0.18)) + 7 * Math.sin(735 * x + count)),
      );
    }
    d.setUint32(n + 28, crc(bytes.subarray(0, n + 28)), true);
    count++;
    send(bytes.subarray(0, 200));
    send(bytes.subarray(200));
  };
  const port = new EventTarget();
  Object.assign(port, {
    getInfo() {
      return { usbVendorId: 0x1a86, usbProductId: 0x55d3 };
    },
    async setSignals() {
      throw Error('Unexpected reset');
    },
    async open(opts) {
      if (open || !online || opts.baudRate !== 2000000) throw Error('Bad open');
      open = true;
      this.readable = new ReadableStream({
        start(controller) {
          send = (b) => controller.enqueue(b);
        },
        cancel() {
          clearInterval(interval);
        },
      });
      this.writable = new WritableStream({
        async write(b) {
          const cmd = new TextDecoder().decode(b).trim();
          commands.push(cmd);
          if (!cmd) {
            clearInterval(interval);
            reply('SPECEND 0 0 1 1 1 0 0 1 0 0 1 1');
            return;
          }
          if (cmd.startsWith('SYNC ')) {
            reply(cmd);
            return;
          }
          if (cmd.startsWith('FREQ ')) frequency = Number(cmd.split(' ')[1]);
          if (cmd.startsWith('SPEC ')) {
            const parts = cmd.split(' ').map(Number),
              n = parts[6];
            rate = [80000000, 40000000, 20000000, 10000000][parts[5]];
            reply('SPEC ' + n + ' ' + rate + ' ' + n + ' ' + frequency);
            count = 0;
            interval = setInterval(() => makeFrame(n), 20);
            return;
          }
          if (cmd.startsWith('CAP20 ')) {
            const source = cmd.endsWith(' 2') ? window.testTraining() : new Float32Array(32760);
            const data = new Uint8Array(40950);
            for (let k = 0; k < 16380; k += 2) {
              const word = (j) =>
                (Math.round(source[j * 2] * 512) & 1023) |
                ((Math.round(-source[j * 2 + 1] * 512) & 1023) << 10);
              const a = word(k),
                b = word(k + 1);
              data.set([a, a >> 8, (a >> 16) | (b << 4), b >> 4, b >> 12], k * 2.5);
            }
            await new Promise((resolve) => setTimeout(resolve, 70));
            reply('DATA 16380 ' + crc(data).toString(16) + ' 1700');
            send(data);
            return;
          }
          const responses = {
            INFO: 'C5SDR 6 burst 16380',
            CAPS: 'CAPS SPEC SPECN SPECCAPS UARTBAUD RXLIMITS GAIN HWAGC IQ8 SERIALLEASE TUNEEXT',
            'TRANSPORT?': 'TRANSPORT UART 2000000',
            'RANGE?': 'RANGE 100 6000 1',
            'GAIN?': 'GAIN HARDWARE -1 0 80 0',
            'LIMITS?':
              'LIMITS {"gain":[0,80,1],"bandwidth":[11,48,1,0],"rates":[80000000,40000000,20000000,10000000],"bits":[8,10]}',
            'SPECINFO?':
              'SPECINFO {"continuous":false,"transports":["UART"],"profiles":[[80000000,0,2048,1,1,0],[20000000,2,2048,1,1,0],[10000000,3,2048,1,1,0]]}',
          };
          if (!(cmd in responses) && !/^(GAIN HARDWARE|BANDWIDTH [0-9]+|FREQ [0-9]+|RELEASE)$/.test(cmd))
            throw Error('Unexpected command ' + cmd);
          reply(responses[cmd] || 'OK');
        },
      });
    },
    async close() {
      clearInterval(interval);
      open = false;
    },
  });
  let approvals = 0;
  radioAPI.requestPort = async () => {
    approvals++;
    return port;
  };
  radioAPI.getPorts = async () => (online && approvals ? [port] : []);
  Object.defineProperty(navigator, 'serial', { value: radioAPI });
  window.mockUSB = {
    commands,
    get open() {
      return open;
    },
    get approvals() {
      return approvals;
    },
    unplug() {
      online = false;
      clearInterval(interval);
      radioAPI.dispatchEvent(Object.assign(new Event('disconnect'), { port }));
    },
    plug() {
      online = true;
      radioAPI.dispatchEvent(Object.assign(new Event('connect'), { port }));
    },
  };
})();
