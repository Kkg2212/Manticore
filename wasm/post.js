// Manticore's input and output, the way Stockfish.js does it (appended to manticore.js).
//
//   node manticore.js                    UCI on stdin / stdout
//   new Worker("manticore.js")           postMessage("uci"); worker.onmessage = e => e.data
//   require("./manticore.js")            .postMessage(cmd), .addMessageListener(fn)
//
// The pthread workers the engine starts load this same file; they skip all of this.
(function () {
  if (typeof ENVIRONMENT_IS_PTHREAD !== "undefined" && ENVIRONMENT_IS_PTHREAD) return;

  var pending = [];
  var ready = false;
  var listeners = [];

  function send(text) {
    String(text).split("\n").forEach(function (line) {
      if (!line.trim()) return;
      if (ready) Module["ccall"]("hn_command", null, ["string"], [line]);
      else pending.push(line);
    });
  }

  Module["hnReady"] = function () {
    ready = true;
    pending.splice(0).forEach(send);
  };
  Module["postMessage"] = send;
  Module["addMessageListener"] = function (fn) { listeners.push(fn); };
  Module["removeMessageListener"] = function (fn) {
    listeners = listeners.filter(function (f) { return f !== fn; });
  };

  var cli = ENVIRONMENT_IS_NODE && typeof require !== "undefined" && require.main === module;

  Module["hnOut"] = function (line) {
    if (listeners.length) listeners.forEach(function (fn) { fn(line); });
    else if (cli) process.stdout.write(line + "\n");
    else if (ENVIRONMENT_IS_WORKER) postMessage(line);
    else console.log(line);
  };

  Module["hnQuit"] = function () {
    if (cli) process.stdout.write("", function () { process.exit(0); });
    else if (ENVIRONMENT_IS_WORKER) close();
  };

  if (cli) {
    // Promises and the (unref'd) thread workers don't keep Node running: this does, until quit.
    setInterval(function () {}, 1 << 30);
    var rl = require("readline").createInterface({ input: process.stdin, terminal: false });
    rl.on("line", send);
    rl.on("close", function () { send("quit"); });
  } else if (ENVIRONMENT_IS_WORKER) {
    self.onmessage = function (e) { send(e.data); };
  }
})();
