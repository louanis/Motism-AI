#!/bin/bash

git clone "https://github.com/smogon/pokemon-showdown.git"
npm install pg
cd pokemon-showdown
npm install
npm audit fix --force
cp config/config-example.js config/config.js

echo "Lance avec : node pokemon-showdown start --no-security"