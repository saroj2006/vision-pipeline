FROM node:22-slim
WORKDIR /app
COPY package*.json ./
RUN npm install --no-audit --no-fund
COPY tsconfig.json ./
COPY src src
RUN npx tsc
CMD ["node", "dist/main.js"]
