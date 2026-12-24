import test from "node:test";
import assert from "node:assert/strict";
import { unitFireStatus } from "./unitFireStatus.ts";

test("burnout, suppression, remaining active fire and incoming risk stay distinct", () => {
  const fire = Array.from({length:64}, () => Array(64).fill(0));
  const unit = {unit_id:"U16", estimated_burning_cells:0, suppressed:0};
  const status = (incoming=false) => unitFireStatus(fire,unit,incoming);
  assert.equal(unitFireStatus(null,unit,false).state,"unknown");
  fire[47][48] = 2;
  assert.equal(status().label,"No fire");
  assert.equal(status(true).label,"Incoming");
  fire[48][48] = 2;
  assert.equal(status().label,"0.4% burned");
  assert.match(status(true).detail,/Incoming spread risk/);
  unit.suppressed = 1;
  assert.equal(status().label,"Suppressed");
  fire[49][49] = 1;
  unit.estimated_burning_cells = 1;
  assert.equal(status().state,"fire");
  for (let r=48;r<64;r++) fire[r].fill(2,48);
  unit.estimated_burning_cells = 0;
  assert.equal(status().label,"99.6% burned");
  assert.match(status().detail,/255\/256 cells burned out .* · 1 suppressed/);
  unit.suppressed = 0;
  assert.equal(status().label,"Fully burned");
});

test("active fronts keep their burned coverage and partial burns show their extent", () => {
  const fire = Array.from({length:64}, () => Array(64).fill(0));
  for (let r=16;r<32;r++) fire[r].fill(2,0,16);
  fire[16].fill(1,0,3);
  fire[48].fill(2,48,56);
  const u5 = unitFireStatus(fire, {unit_id:"U5", estimated_burning_cells:3}, false);
  const u16 = unitFireStatus(fire, {unit_id:"U16", estimated_burning_cells:0}, false);
  assert.equal(u5.label,"3 active");
  assert.equal(u5.percent,98.8);
  assert.equal(u16.label,"3.1% burned");
});
