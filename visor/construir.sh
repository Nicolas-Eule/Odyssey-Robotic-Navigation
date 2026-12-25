#!/usr/bin/env sh
# Genera docs/index.html: una sola pagina, sin servidor ni conexion.
set -e
cd "$(dirname "$0")"
[ -d node_modules/three ] || npm install --no-audit --no-fund three@0.170.0 esbuild@0.24.0
npx esbuild app.js --bundle --minify --format=iife --outfile=app.min.js --log-level=warning
node -e '
const fs=require("fs");const h=fs.readFileSync("plantilla.html","utf8"),j=fs.readFileSync("app.min.js","utf8").replace(/<\/script/gi,"<\\/script");
const c=h+"\n<script>\n"+j+"\n</script>\n";fs.writeFileSync("pagina.html",c);
fs.writeFileSync("../docs/index.html","<!doctype html>\n<html lang=\"es\">\n<head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1,viewport-fit=cover\"><style>[hidden]{display:none!important}</style></head>\n<body>\n"+c+"</body>\n</html>\n");'
rm app.min.js; ls -la ../docs/index.html
