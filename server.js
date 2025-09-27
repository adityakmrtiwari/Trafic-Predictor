const express = require("express");
const { exec } = require("child_process");
const path = require("path");

const app = express();
// CORS middleware
const allowedOrigins = process.env.ALLOWED_ORIGINS ? process.env.ALLOWED_ORIGINS.split(',') : ["http://localhost:3000", "http://127.0.0.1:5500"];
app.use((req, res, next) => {
  const origin = req.headers.origin;
  if (allowedOrigins.includes(origin)) {
    res.header("Access-Control-Allow-Origin", origin);
    res.header("Access-Control-Allow-Credentials", "true");
  }
  res.header("Access-Control-Allow-Methods", "GET,POST,PUT,DELETE,OPTIONS");
  res.header("Access-Control-Allow-Headers", "Content-Type");
  if (req.method === "OPTIONS") {
    return res.sendStatus(200);
  }
  next();
});
app.use(express.json());
app.use(express.static("public")); // serve index.html

app.post("/predict", (req, res) => {
  const inputs = req.body.input;  // e.g. [0,89,2,288.28,1,9,2,2022,10]
  const command = `python predict.py ${inputs.join(" ")}`;

  exec(command, (err, stdout, stderr) => {
    if (err) {
      console.error(stderr);
      return res.status(500).send("Prediction failed.");
    }
    res.json({ prediction: stdout.trim() });
  });
});

app.listen(3000, () => {
  console.log("Server running on http://localhost:3000");
});
