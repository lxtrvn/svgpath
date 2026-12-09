import React, { useState, useRef, useEffect } from 'react';

// --- Geometric & Vectorization Helpers ---

// Ramer-Douglas-Peucker polyline simplification
function simplifyPolygon(points, epsilon) {
  if (points.length <= 3) return points;
  let maxDist = 0;
  let index = 0;
  const end = points.length - 1;

  const perpDist = (pt, lineStart, lineEnd) => {
    let dx = lineEnd[0] - lineStart[0];
    let dy = lineEnd[1] - lineStart[1];
    if (dx === 0 && dy === 0) {
      dx = pt[0] - lineStart[0];
      dy = pt[1] - lineStart[1];
      return Math.hypot(dx, dy);
    }
    const t = ((pt[0] - lineStart[0]) * dx + (pt[1] - lineStart[1]) * dy) / (dx * dx + dy * dy);
    const clampedT = Math.max(0, Math.min(1, t));
    const projX = lineStart[0] + clampedT * dx;
    const projY = lineStart[1] + clampedT * dy;
    return Math.hypot(pt[0] - projX, pt[1] - projY);
  };

  for (let i = 1; i < end; i++) {
    const d = perpDist(points[i], points[0], points[end]);
    if (d > maxDist) {
      index = i;
      maxDist = d;
    }
  }

  if (maxDist > epsilon) {
    const res1 = simplifyPolygon(points.slice(0, index + 1), epsilon);
    const res2 = simplifyPolygon(points.slice(index), epsilon);
    return [...res1.slice(0, -1), ...res2];
  } else {
    return [points[0], points[end]];
  }
}

// Compute visual center (Pole of Inaccessibility approximation) inside a pixel region
function findVisualCenter(pixels, regionMask, width, height) {
  let minX = width, maxX = 0, minY = height, maxY = 0;
  let sumX = 0, sumY = 0;
  for (let i = 0; i < pixels.length; i++) {
    const [x, y] = pixels[i];
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    sumX += x;
    sumY += y;
  }

  const cx = Math.round(sumX / pixels.length);
  const cy = Math.round(sumY / pixels.length);

  // Sample grid inside bounding box to maximize distance to region boundary
  let bestX = cx;
  let bestY = cy;
  let maxMinDistSq = -1;

  // Collect boundary pixels for fast distance evaluation
  const boundary = [];
  for (let i = 0; i < pixels.length; i++) {
    const [x, y] = pixels[i];
    if (
      x === 0 || y === 0 || x === width - 1 || y === height - 1 ||
      !regionMask[y * width + (x - 1)] ||
      !regionMask[y * width + (x + 1)] ||
      !regionMask[(y - 1) * width + x] ||
      !regionMask[(y + 1) * width + x]
    ) {
      boundary.push([x, y]);
    }
  }

  if (boundary.length === 0) return { x: cx, y: cy, radius: 4 };

  const stepX = Math.max(1, Math.floor((maxX - minX) / 14));
  const stepY = Math.max(1, Math.floor((maxY - minY) / 14));

  for (let y = minY; y <= maxY; y += stepY) {
    for (let x = minX; x <= maxX; x += stepX) {
      if (!regionMask[y * width + x]) continue;
      let minDistSq = Infinity;
      for (let b = 0; b < boundary.length; b++) {
        const dx = x - boundary[b][0];
        const dy = y - boundary[b][1];
        const dSq = dx * dx + dy * dy;
        if (dSq < minDistSq) minDistSq = dSq;
      }
      if (minDistSq > maxMinDistSq) {
        maxMinDistSq = minDistSq;
        bestX = x;
        bestY = y;
      }
    }
  }

  return {
    x: bestX + 0.5,
    y: bestY + 0.5,
    radius: Math.sqrt(Math.max(0, maxMinDistSq))
  };
}

// Trace exact closed grid boundary loops (outer contour + holes) into SVG path data
function traceRegionContours(pixels, regionMask, width, height, simplifyEps = 1.1) {
  // Build directed half-edges around every pixel in the region (clockwise outer, counter-clockwise holes)
  const edgeMap = new Map(); // startKey -> array of endPoints

  const addEdge = (x1, y1, x2, y2) => {
    const key = `${x1},${y1}`;
    if (!edgeMap.has(key)) edgeMap.set(key, []);
    edgeMap.get(key).push([x2, y2]);
  };

  for (let i = 0; i < pixels.length; i++) {
    const [x, y] = pixels[i];
    // Top edge
    if (y === 0 || !regionMask[(y - 1) * width + x]) addEdge(x, y, x + 1, y);
    // Right edge
    if (x === width - 1 || !regionMask[y * width + (x + 1)]) addEdge(x + 1, y, x + 1, y + 1);
    // Bottom edge
    if (y === height - 1 || !regionMask[(y + 1) * width + x]) addEdge(x + 1, y + 1, x, y + 1);
    // Left edge
    if (x === 0 || !regionMask[y * width + (x - 1)]) addEdge(x, y + 1, x, y);
  }

  const loops = [];
  for (const [startKey, targets] of edgeMap.entries()) {
    while (targets.length > 0) {
      const [sx, sy] = startKey.split(',').map(Number);
      const loop = [[sx, sy]];
      let [cx, cy] = targets.pop();

      let guard = 0;
      while ((cx !== sx || cy !== sy) && guard < 50000) {
        guard++;
        loop.push([cx, cy]);
        const nextKey = `${cx},${cy}`;
        const nextTargets = edgeMap.get(nextKey);
        if (!nextTargets || nextTargets.length === 0) break;
        [cx, cy] = nextTargets.pop();
      }
      if (loop.length >= 3) {
        loops.push(loop);
      }
    }
  }

  // Simplify each loop and format as SVG path commands
  let d = '';
  for (const loop of loops) {
    // Remove collinear grid steps before RDP
    const cleaned = [];
    for (let i = 0; i < loop.length; i++) {
      const prev = loop[(i - 1 + loop.length) % loop.length];
      const curr = loop[i];
      const next = loop[(i + 1) % loop.length];
      const dx1 = curr[0] - prev[0];
      const dy1 = curr[1] - prev[1];
      const dx2 = next[0] - curr[0];
      const dy2 = next[1] - curr[1];
      if (dx1 * dy2 !== dy1 * dx2) {
        cleaned.push(curr);
      }
    }

    if (cleaned.length < 3) continue;
    const closed = [...cleaned, cleaned[0]];
    const simplified = simplifyPolygon(closed, simplifyEps);
    if (simplified.length < 4) continue;

    const pts = simplified.slice(0, -1);
    d += `M ${pts[0][0].toFixed(1)} ${pts[0][1].toFixed(1)} `;
    for (let i = 1; i < pts.length; i++) {
      d += `L ${pts[i][0].toFixed(1)} ${pts[i][1].toFixed(1)} `;
    }
    d += 'Z ';
  }

  return d.trim();
}

// Generate readable color names from RGB values
function getApproxColorName(r, g, b) {
  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  const l = (max + min) / 2 / 255;
  const d = max - min;

  if (d < 18) {
    if (l > 0.88) return 'Pure White';
    if (l > 0.68) return 'Silver Mist';
    if (l > 0.42) return 'Slate Gray';
    if (l > 0.2) return 'Charcoal';
    return 'Obsidian Black';
  }

  let h = 0;
  if (max === r) h = ((g - b) / d + (g < b ? 6 : 0)) * 60;
  else if (max === g) h = ((b - r) / d + 2) * 60;
  else h = ((r - g) / d + 4) * 60;

  const prefix = l > 0.72 ? 'Light ' : l < 0.32 ? 'Deep ' : '';
  if (h < 18 || h >= 342) return `${prefix}Crimson`;
  if (h < 42) return `${prefix}Amber`;
  if (h < 68) return `${prefix}Gold`;
  if (h < 150) return `${prefix}Emerald`;
  if (h < 195) return `${prefix}Teal`;
  if (h < 250) return `${prefix}Cobalt`;
  if (h < 295) return `${prefix}Violet`;
  return `${prefix}Rose`;
}

export default function App() {
  // Image & configuration state
  const [imageSrc, setImageSrc] = useState(null);
  const [imageName, setImageName] = useState('');
  const [numColors, setNumColors] = useState(10);
  const [minRegionArea, setMinRegionArea] = useState(35);
  const [smoothing, setSmoothing] = useState(1.1);
  const [includeLegendInSvg, setIncludeLegendInSvg] = useState(true);

  // Processing state
  const [isProcessing, setIsProcessing] = useState(false);
  const [progressMsg, setProgressMsg] = useState('');
  const [errorMsg, setErrorMsg] = useState('');

  // Vector geometry state
  const [palette, setPalette] = useState([]); // [{id, rgb, hex, name, count}]
  const [regions, setRegions] = useState([]); // [{id, colorId, centroid, inscribedRadius, pathSvg, area}]
  const [svgDimensions, setSvgDimensions] = useState({ width: 400, height: 400 });

  // Interactive preview, inspector & zoom/pan state
  const [viewMode, setViewMode] = useState('outline'); // 'outline' | 'colored' | 'split'
  const [splitPercent, setSplitPercent] = useState(50);
  const [showNumbers, setShowNumbers] = useState(true);
  const [highlightedColorId, setHighlightedColorId] = useState(null);
  const [selectedRegionId, setSelectedRegionId] = useState(null);
  const [hoveredRegionId, setHoveredRegionId] = useState(null);
  const [copiedKey, setCopiedKey] = useState('');
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [isDragging, setIsDragging] = useState(false);
  const dragStartRef = useRef({ x: 0, y: 0 });

  // Load a crisp sample vector artwork on initial load so user can test immediately
  useEffect(() => {
    const sampleCanvas = document.createElement('canvas');
    sampleCanvas.width = 360;
    sampleCanvas.height = 280;
    const ctx = sampleCanvas.getContext('2d');

    // Sky gradient bands
    ctx.fillStyle = '#fef3c7';
    ctx.fillRect(0, 0, 360, 180);
    ctx.fillStyle = '#fde68a';
    ctx.fillRect(0, 80, 360, 100);

    // Sun
    ctx.fillStyle = '#f97316';
    ctx.beginPath();
    ctx.arc(250, 95, 42, 0, Math.PI * 2);
    ctx.fill();

    // Distant Mountains
    ctx.fillStyle = '#6366f1';
    ctx.beginPath();
    ctx.moveTo(0, 180);
    ctx.lineTo(95, 85);
    ctx.lineTo(195, 180);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = '#4f46e5';
    ctx.beginPath();
    ctx.moveTo(120, 180);
    ctx.lineTo(235, 95);
    ctx.lineTo(360, 180);
    ctx.closePath();
    ctx.fill();

    // Rolling Hills
    ctx.fillStyle = '#10b981';
    ctx.beginPath();
    ctx.moveTo(0, 175);
    ctx.quadraticCurveTo(130, 145, 250, 195);
    ctx.lineTo(250, 280);
    ctx.lineTo(0, 280);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = '#059669';
    ctx.beginPath();
    ctx.moveTo(140, 280);
    ctx.quadraticCurveTo(260, 155, 360, 175);
    ctx.lineTo(360, 280);
    ctx.closePath();
    ctx.fill();

    setImageName('mountain-sunrise-sample');
    setImageSrc(sampleCanvas.toDataURL());
    setSvgDimensions({ width: 360, height: 280 });
    processImage(sampleCanvas, 8, 35, 1.1);
  }, []);

  // Handle image upload
  const handleImageUpload = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setImageName(file.name.replace(/\.[^/.]+$/, ''));
    const reader = new FileReader();
    reader.onload = (event) => {
      const img = new Image();
      img.onload = () => {
        const maxDim = 420;
        let w = img.width;
        let h = img.height;
        if (w > h) {
          if (w > maxDim) {
            h = Math.round((h * maxDim) / w);
            w = maxDim;
          }
        } else {
          if (h > maxDim) {
            w = Math.round((w * maxDim) / h);
            h = maxDim;
          }
        }

        const canvas = document.createElement('canvas');
        canvas.width = w;
        canvas.height = h;
        const ctx = canvas.getContext('2d');
        ctx.drawImage(img, 0, 0, w, h);

        setImageSrc(canvas.toDataURL());
        setSvgDimensions({ width: w, height: h });
        setZoom(1);
        setPan({ x: 0, y: 0 });
        processImage(canvas, numColors, minRegionArea, smoothing);
      };
      img.src = event.target.result;
    };
    reader.readAsDataURL(file);
  };

  // Full Raster-to-Vector Pipeline
  const processImage = (sourceCanvas, targetColors, minArea, simplifyEps) => {
    setIsProcessing(true);
    setErrorMsg('');
    setProgressMsg('Quantizing color palette & smoothing noise...');

    setTimeout(() => {
      try {
        const ctx = sourceCanvas.getContext('2d');
        const width = sourceCanvas.width;
        const height = sourceCanvas.height;
        const imgData = ctx.getImageData(0, 0, width, height);
        const data = imgData.data;

        // 1. Sample pixels for Median-Cut Palette Quantization
        const pixels = [];
        for (let i = 0; i < data.length; i += 4) {
          if (data[i + 3] > 128) {
            pixels.push([data[i], data[i + 1], data[i + 2]]);
          }
        }

        if (pixels.length === 0) {
          throw new Error('Uploaded image appears completely transparent.');
        }

        const medianCut = (pxs, depth) => {
          if (depth === 0 || pxs.length <= 1) {
            let r = 0, g = 0, b = 0;
            for (let i = 0; i < pxs.length; i++) {
              r += pxs[i][0];
              g += pxs[i][1];
              b += pxs[i][2];
            }
            const len = pxs.length || 1;
            return [[Math.round(r / len), Math.round(g / len), Math.round(b / len)]];
          }
          let minR = 255, maxR = 0, minG = 255, maxG = 0, minB = 255, maxB = 0;
          for (let i = 0; i < pxs.length; i++) {
            const p = pxs[i];
            if (p[0] < minR) minR = p[0];
            if (p[0] > maxR) maxR = p[0];
            if (p[1] < minG) minG = p[1];
            if (p[1] > maxG) maxG = p[1];
            if (p[2] < minB) minB = p[2];
            if (p[2] > maxB) maxB = p[2];
          }
          const rSpan = maxR - minR;
          const gSpan = maxG - minG;
          const bSpan = maxB - minB;
          const ch = rSpan >= gSpan && rSpan >= bSpan ? 0 : gSpan >= bSpan ? 1 : 2;
          pxs.sort((a, b) => a[ch] - b[ch]);
          const mid = Math.floor(pxs.length / 2);
          return [...medianCut(pxs.slice(0, mid), depth - 1), ...medianCut(pxs.slice(mid), depth - 1)];
        };

        // Generate slightly larger buckets then prune/merge down to exact targetColors
        const initDepth = Math.ceil(Math.log2(Math.max(2, targetColors)));
        let rawPalette = medianCut(pixels, initDepth);

        // Merge closest color pairs until exact targetColors count is met
        while (rawPalette.length > targetColors) {
          let bestI = 0, bestJ = 1, minD = Infinity;
          for (let i = 0; i < rawPalette.length; i++) {
            for (let j = i + 1; j < rawPalette.length; j++) {
              const dr = rawPalette[i][0] - rawPalette[j][0];
              const dg = rawPalette[i][1] - rawPalette[j][1];
              const db = rawPalette[i][2] - rawPalette[j][2];
              const d = dr * dr + dg * dg + db * db;
              if (d < minD) {
                minD = d;
                bestI = i;
                bestJ = j;
              }
            }
          }
          const merged = [
            Math.round((rawPalette[bestI][0] + rawPalette[bestJ][0]) / 2),
            Math.round((rawPalette[bestI][1] + rawPalette[bestJ][1]) / 2),
            Math.round((rawPalette[bestI][2] + rawPalette[bestJ][2]) / 2)
          ];
          rawPalette.splice(bestJ, 1);
          rawPalette[bestI] = merged;
        }

        // Sort palette from lightest to darkest for intuitive numbering
        rawPalette.sort(
          (a, b) =>
            b[0] * 0.299 + b[1] * 0.587 + b[2] * 0.114 -
            (a[0] * 0.299 + a[1] * 0.587 + a[2] * 0.114)
        );

        const formattedPalette = rawPalette.map((rgb, idx) => ({
          id: idx + 1,
          rgb,
          hex: `#${((1 << 24) + (rgb[0] << 16) + (rgb[1] << 8) + rgb[2]).toString(16).slice(1)}`,
          name: getApproxColorName(rgb[0], rgb[1], rgb[2]),
          count: 0
        }));

        // 2. Map every pixel to nearest palette color
        const colorGrid = new Int32Array(width * height);
        for (let y = 0; y < height; y++) {
          for (let x = 0; x < width; x++) {
            const idx = (y * width + x) * 4;
            const pIdx = y * width + x;
            const r = data[idx], g = data[idx + 1], b = data[idx + 2];
            let minDist = Infinity;
            let bestId = 1;
            for (let c = 0; c < formattedPalette.length; c++) {
              const pal = formattedPalette[c];
              const dr = r - pal.rgb[0];
              const dg = g - pal.rgb[1];
              const db = b - pal.rgb[2];
              const dist = dr * dr + dg * dg + db * db;
              if (dist < minDist) {
                minDist = dist;
                bestId = pal.id;
              }
            }
            colorGrid[pIdx] = bestId;
          }
        }

        // 3. Connected Components & Merging Tiny Regions into Neighboring Regions
        setProgressMsg('Merging small regions & tracing vector contours...');

        const findComponents = () => {
          const visited = new Uint8Array(width * height);
          const comps = [];
          for (let y = 0; y < height; y++) {
            for (let x = 0; x < width; x++) {
              const startIdx = y * width + x;
              if (visited[startIdx]) continue;
              const cId = colorGrid[startIdx];
              const queue = [startIdx];
              visited[startIdx] = 1;
              const compPixels = [];
              let head = 0;

              while (head < queue.length) {
                const curr = queue[head++];
                const cx = curr % width;
                const cy = (curr - cx) / width;
                compPixels.push([cx, cy]);

                if (cx > 0) {
                  const n = curr - 1;
                  if (!visited[n] && colorGrid[n] === cId) {
                    visited[n] = 1;
                    queue.push(n);
                  }
                }
                if (cx < width - 1) {
                  const n = curr + 1;
                  if (!visited[n] && colorGrid[n] === cId) {
                    visited[n] = 1;
                    queue.push(n);
                  }
                }
                if (cy > 0) {
                  const n = curr - width;
                  if (!visited[n] && colorGrid[n] === cId) {
                    visited[n] = 1;
                    queue.push(n);
                  }
                }
                if (cy < height - 1) {
                  const n = curr + width;
                  if (!visited[n] && colorGrid[n] === cId) {
                    visited[n] = 1;
                    queue.push(n);
                  }
                }
              }
              comps.push({ colorId: cId, pixels: compPixels });
            }
          }
          return comps;
        };

        // Pass 1: absorb components smaller than minArea into their dominant neighbor color
        let components = findComponents();
        components.sort((a, b) => a.pixels.length - b.pixels.length);

        for (const comp of components) {
          if (comp.pixels.length >= minArea) continue;
          const neighborCounts = new Map();
          for (const [px, py] of comp.pixels) {
            const dirs = [
              [px - 1, py],
              [px + 1, py],
              [px, py - 1],
              [px, py + 1]
            ];
            for (const [nx, ny] of dirs) {
              if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                const nColor = colorGrid[ny * width + nx];
                if (nColor !== comp.colorId) {
                  neighborCounts.set(nColor, (neighborCounts.get(nColor) || 0) + 1);
                }
              }
            }
          }
          if (neighborCounts.size > 0) {
            let bestNeighborColor = comp.colorId;
            let maxCount = -1;
            for (const [nCol, cnt] of neighborCounts.entries()) {
              if (cnt > maxCount) {
                maxCount = cnt;
                bestNeighborColor = nCol;
              }
            }
            for (const [px, py] of comp.pixels) {
              colorGrid[py * width + px] = bestNeighborColor;
            }
          }
        }

        // Pass 2: Extract final merged connected components & convert each into SVG <path>
        const finalComponents = findComponents();
        const vectorRegions = [];
        const regionMask = new Uint8Array(width * height);
        let regionId = 1;

        for (const comp of finalComponents) {
          if (comp.pixels.length < 4) continue;

          // Populate mask for current region
          for (let i = 0; i < comp.pixels.length; i++) {
            const [px, py] = comp.pixels[i];
            regionMask[py * width + px] = 1;
          }

          const pathSvg = traceRegionContours(comp.pixels, regionMask, width, height, simplifyEps);
          const center = findVisualCenter(comp.pixels, regionMask, width, height);

          // Clear mask for next region
          for (let i = 0; i < comp.pixels.length; i++) {
            const [px, py] = comp.pixels[i];
            regionMask[py * width + px] = 0;
          }

          if (pathSvg) {
            vectorRegions.push({
              id: regionId++,
              colorId: comp.colorId,
              centroid: { x: center.x, y: center.y },
              inscribedRadius: center.radius,
              pathSvg,
              area: comp.pixels.length
            });

            const palEntry = formattedPalette.find((p) => p.id === comp.colorId);
            if (palEntry) palEntry.count++;
          }
        }

        // Filter out unused palette entries if any were completely merged away
        const activePalette = formattedPalette.filter((p) => p.count > 0);

        setPalette(activePalette);
        setRegions(vectorRegions);
        setHighlightedColorId(null);
        setSelectedRegionId(vectorRegions.length > 0 ? vectorRegions[0].id : null);
        setHoveredRegionId(null);
        setIsProcessing(false);
        setProgressMsg('');
      } catch (err) {
        console.error(err);
        setErrorMsg('Failed to vectorize image. Please try another file.');
        setIsProcessing(false);
      }
    }, 40);
  };

  // Trigger re-vectorization when sliders change
  const reprocessWithSettings = (newColors, newMinArea, newSmoothing) => {
    if (!imageSrc) return;
    const img = new Image();
    img.onload = () => {
      const canvas = document.createElement('canvas');
      canvas.width = svgDimensions.width;
      canvas.height = svgDimensions.height;
      const ctx = canvas.getContext('2d');
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      processImage(canvas, newColors, newMinArea, newSmoothing);
    };
    img.src = imageSrc;
  };

  // Serialize standalone SVG string (Printable Outline OR Colored SVG)
  // Every numbered area is strictly 1 closed <path> element with fill-rule="evenodd"
  const buildStandaloneSvg = ({ colored = false, includeLegend = true }) => {
    const { width, height } = svgDimensions;
    const colsPerRow = Math.min(5, Math.max(1, palette.length));
    const legendRows = includeLegend ? Math.ceil(palette.length / colsPerRow) : 0;
    const legendHeight = includeLegend ? 36 + legendRows * 28 : 0;
    const totalHeight = height + legendHeight;

    let svg = `<?xml version="1.0" encoding="UTF-8"?>\n`;
    svg += `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${totalHeight}" width="${width}" height="${totalHeight}">\n`;
    svg += `  <title>${imageName || 'Color-by-Number'} (${colored ? 'Colored Reference' : 'Printable Outline'})</title>\n`;
    svg += `  <style>\n`;
    svg += `    .region-shape { stroke: #333333; stroke-width: 0.5; stroke-linejoin: round; stroke-linecap: round; fill-rule: evenodd; }\n`;
    svg += `    .region-label { font-family: Arial, Helvetica, sans-serif; fill: #222222; text-anchor: middle; dominant-baseline: central; font-weight: 600; }\n`;
    svg += `    .legend-title { font-family: Arial, Helvetica, sans-serif; font-size: 11px; font-weight: bold; fill: #1e293b; }\n`;
    svg += `    .legend-text { font-family: Arial, Helvetica, sans-serif; font-size: 9px; fill: #334155; }\n`;
    svg += `  </style>\n`;

    // Page background
    svg += `  <rect x="0" y="0" width="${width}" height="${totalHeight}" fill="#ffffff" />\n`;

    // Strictly one <path> shape per numbered area (grouped optionally with its <text> label without backing circles)
    svg += `  <g id="numbered-areas">\n`;
    for (const reg of regions) {
      const pal = palette.find((p) => p.id === reg.colorId);
      const hex = pal ? pal.hex : '#ffffff';
      const fillHex = colored ? hex : '#ffffff';
      const fontSize = Math.max(5.5, Math.min(11, reg.inscribedRadius * 0.95));

      svg += `    <g class="numbered-area" data-region-index="${reg.id}" data-color-number="${reg.colorId}">\n`;
      svg += `      <path id="region-${reg.id}" data-region-index="${reg.id}" data-color-number="${reg.colorId}" data-hex="${hex}" d="${reg.pathSvg}" fill="${fillHex}" fill-rule="evenodd" class="region-shape" />\n`;
      if ((!colored || showNumbers) && reg.area >= 14) {
        svg += `      <text x="${reg.centroid.x.toFixed(1)}" y="${reg.centroid.y.toFixed(1)}" font-size="${fontSize.toFixed(1)}" class="region-label">${reg.colorId}</text>\n`;
      }
      svg += `    </g>\n`;
    }
    svg += `  </g>\n`;

    // Optional Vector Color Key Legend
    if (includeLegend && palette.length > 0) {
      svg += `  <g id="legend" transform="translate(0, ${height})">\n`;
      svg += `    <line x1="0" y1="0" x2="${width}" y2="0" stroke="#cbd5e1" stroke-width="0.75" />\n`;
      svg += `    <text x="12" y="20" class="legend-title">COLOR KEY PALETTE</text>\n`;

      const colWidth = (width - 24) / colsPerRow;
      palette.forEach((col, idx) => {
        const r = Math.floor(idx / colsPerRow);
        const c = idx % colsPerRow;
        const x = 12 + c * colWidth;
        const y = 30 + r * 26;
        svg += `    <g transform="translate(${x.toFixed(1)}, ${y.toFixed(1)})">\n`;
        svg += `      <rect x="0" y="0" width="16" height="16" rx="3" fill="${col.hex}" stroke="#333333" stroke-width="0.5" />\n`;
        svg += `      <text x="22" y="11" class="legend-text"><tspan font-weight="bold">#${col.id}</tspan> ${col.name} (${col.hex})</text>\n`;
        svg += `    </g>\n`;
      });
      svg += `  </g>\n`;
    }

    svg += `</svg>`;
    return svg;
  };

  // Build standalone single-shape SVG for one individual numbered area
  const buildSingleRegionSvg = (reg, { colored = true, includeLabel = true } = {}) => {
    if (!reg) return '';
    const { width, height } = svgDimensions;
    const pal = palette.find((p) => p.id === reg.colorId);
    const hex = pal ? pal.hex : '#ffffff';
    const fillHex = colored ? hex : '#ffffff';
    const fontSize = Math.max(5.5, Math.min(11, reg.inscribedRadius * 0.95));

    let svg = `<?xml version="1.0" encoding="UTF-8"?>\n`;
    svg += `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}">\n`;
    svg += `  <title>Region #${reg.id} (Color #${reg.colorId})</title>\n`;
    svg += `  <path id="region-${reg.id}" data-region-index="${reg.id}" data-color-number="${reg.colorId}" data-hex="${hex}" d="${reg.pathSvg}" fill="${fillHex}" fill-rule="evenodd" stroke="#333333" stroke-width="0.5" stroke-linejoin="round" stroke-linecap="round" />\n`;
    if (includeLabel && reg.area >= 14) {
      svg += `  <text x="${reg.centroid.x.toFixed(1)}" y="${reg.centroid.y.toFixed(1)}" font-size="${fontSize.toFixed(1)}" font-family="Arial, Helvetica, sans-serif" font-weight="600" fill="#222222" text-anchor="middle" dominant-baseline="central">${reg.colorId}</text>\n`;
    }
    svg += `</svg>`;
    return svg;
  };

  // Build clean <path> element snippet for inspector display & copy
  const getSinglePathMarkup = (reg) => {
    if (!reg) return '';
    const pal = palette.find((p) => p.id === reg.colorId);
    const hex = pal ? pal.hex : '#ffffff';
    return `<path id="region-${reg.id}" data-region-index="${reg.id}" data-color-number="${reg.colorId}" data-hex="${hex}" d="${reg.pathSvg}" fill="${hex}" fill-rule="evenodd" stroke="#333333" stroke-width="0.5" />`;
  };

  // Copy text to clipboard with brief confirmation state
  const handleCopyText = async (text, key) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedKey(key);
      setTimeout(() => setCopiedKey(''), 1800);
    } catch {
      const ta = document.createElement('textarea');
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      document.body.removeChild(ta);
      setCopiedKey(key);
      setTimeout(() => setCopiedKey(''), 1800);
    }
  };

  // Download SVG file helper
  const triggerSvgDownload = (colored) => {
    const svgContent = buildStandaloneSvg({
      colored,
      includeLegend: includeLegendInSvg
    });
    const blob = new Blob([svgContent], { type: 'image/svg+xml;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    const suffix = colored ? 'colored-reference' : 'printable-outline';
    link.download = `${imageName || 'color-by-number'}-${suffix}.svg`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  // Download individual numbered area SVG file
  const triggerSingleRegionDownload = (reg, colored = true) => {
    if (!reg) return;
    const svgContent = buildSingleRegionSvg(reg, { colored, includeLabel: showNumbers });
    const blob = new Blob([svgContent], { type: 'image/svg+xml;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `${imageName || 'color-by-number'}-region-${reg.id}-color-${reg.colorId}.svg`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  // Pan & Zoom handlers for inspecting crisp vector edges
  const handleMouseDown = (e) => {
    if (e.button !== 0) return;
    setIsDragging(true);
    dragStartRef.current = { x: e.clientX - pan.x, y: e.clientY - pan.y };
  };

  const handleMouseMove = (e) => {
    if (!isDragging) return;
    setPan({
      x: e.clientX - dragStartRef.current.x,
      y: e.clientY - dragStartRef.current.y
    });
  };

  const handleMouseUp = () => setIsDragging(false);

  const handleWheel = (e) => {
    e.preventDefault();
    const delta = e.deltaY < 0 ? 0.2 : -0.2;
    setZoom((prev) => Math.max(0.5, Math.min(8, +(prev + delta).toFixed(2))));
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col font-sans">
      {/* Top Header */}
      <header className="bg-white border-b border-slate-200 sticky top-0 z-30 shadow-sm">
        <div className="max-w-7xl mx-auto px-4 py-3.5 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center space-x-3">
            <div className="w-10 h-10 bg-indigo-600 rounded-xl flex items-center justify-center text-white font-bold text-lg shadow-sm">
              <svg className="w-6 h-6" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z" />
              </svg>
            </div>
            <div>
              <h1 className="text-lg font-bold text-slate-900 leading-tight">
                Vector Color-by-Number Studio
              </h1>
              <p className="text-xs text-slate-500">
                True closed SVG &lt;path&gt; contour tracing &amp; printable vector export
              </p>
            </div>
          </div>

          {/* View Mode Switcher */}
          <div className="flex items-center bg-slate-100 p-1 rounded-xl border border-slate-200">
            {[
              { id: 'outline', label: 'Printable Outline' },
              { id: 'colored', label: 'Colored Preview' },
              { id: 'split', label: 'Split Compare' }
            ].map((tab) => (
              <button
                key={tab.id}
                onClick={() => setViewMode(tab.id)}
                className={`px-3.5 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                  viewMode === tab.id
                    ? 'bg-white text-indigo-600 shadow-sm'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>
      </header>

      {/* Main Workspace */}
      <main className="flex-1 max-w-7xl w-full mx-auto p-4 md:p-6 grid grid-cols-1 lg:grid-cols-12 gap-6">
        
        {/* Left Sidebar Controls */}
        <aside className="lg:col-span-4 space-y-5">
          
          {/* 1. Image Source */}
          <div className="bg-white rounded-2xl p-5 shadow-sm border border-slate-200">
            <h2 className="text-xs font-bold uppercase tracking-wider text-slate-400 mb-3">
              1. Source Artwork
            </h2>
            <label className="flex flex-col items-center justify-center border-2 border-dashed border-slate-300 hover:border-indigo-500 rounded-xl p-4 cursor-pointer bg-slate-50 hover:bg-indigo-50/40 transition-all group">
              <span className="text-sm font-semibold text-slate-700 group-hover:text-indigo-600">
                Upload Image (PNG, JPG, WEBP)
              </span>
              <span className="text-xs text-slate-400 mt-1">
                Automatically traces closed vector regions
              </span>
              <input type="file" accept="image/*" onChange={handleImageUpload} className="hidden" />
            </label>
            {imageName && (
              <div className="mt-2.5 flex items-center justify-between text-xs text-slate-600 bg-slate-50 px-3 py-1.5 rounded-lg border border-slate-100">
                <span className="truncate font-medium">{imageName}</span>
                <span className="text-slate-400 ml-2 shrink-0">
                  {svgDimensions.width}×{svgDimensions.height}px
                </span>
              </div>
            )}
          </div>

          {/* 2. Vectorization & Quantization Parameters */}
          <div className="bg-white rounded-2xl p-5 shadow-sm border border-slate-200 space-y-4">
            <h2 className="text-xs font-bold uppercase tracking-wider text-slate-400">
              2. Vector &amp; Palette Settings
            </h2>

            {/* Palette Color Count */}
            <div>
              <div className="flex justify-between text-xs font-semibold mb-1">
                <span className="text-slate-700">Palette Colors</span>
                <span className="text-indigo-600">{numColors} colors</span>
              </div>
              <input
                type="range"
                min="3"
                max="20"
                step="1"
                value={numColors}
                disabled={isProcessing}
                onChange={(e) => {
                  const val = parseInt(e.target.value, 10);
                  setNumColors(val);
                  reprocessWithSettings(val, minRegionArea, smoothing);
                }}
                className="w-full accent-indigo-600 cursor-pointer"
              />
            </div>

            {/* Minimum Region Area Threshold */}
            <div>
              <div className="flex justify-between text-xs font-semibold mb-1">
                <span className="text-slate-700">Merge Small Regions (&lt; px²)</span>
                <span className="text-indigo-600">{minRegionArea} px²</span>
              </div>
              <input
                type="range"
                min="10"
                max="150"
                step="5"
                value={minRegionArea}
                disabled={isProcessing}
                onChange={(e) => {
                  const val = parseInt(e.target.value, 10);
                  setMinRegionArea(val);
                  reprocessWithSettings(numColors, val, smoothing);
                }}
                className="w-full accent-indigo-600 cursor-pointer"
              />
            </div>

            {/* Path Smoothing (RDP Epsilon) */}
            <div>
              <div className="flex justify-between text-xs font-semibold mb-1">
                <span className="text-slate-700">Vector Path Simplification</span>
                <span className="text-indigo-600">{smoothing.toFixed(1)}</span>
              </div>
              <input
                type="range"
                min="0.4"
                max="2.5"
                step="0.1"
                value={smoothing}
                disabled={isProcessing}
                onChange={(e) => {
                  const val = parseFloat(e.target.value);
                  setSmoothing(val);
                  reprocessWithSettings(numColors, minRegionArea, val);
                }}
                className="w-full accent-indigo-600 cursor-pointer"
              />
            </div>
          </div>

          {/* 3. Vector SVG Export */}
          <div className="bg-white rounded-2xl p-5 shadow-sm border border-slate-200 space-y-3">
            <h2 className="text-xs font-bold uppercase tracking-wider text-slate-400">
              3. True Vector SVG Export
            </h2>

            <label className="flex items-center space-x-2 text-xs font-medium text-slate-700 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={includeLegendInSvg}
                onChange={(e) => setIncludeLegendInSvg(e.target.checked)}
                className="rounded text-indigo-600 accent-indigo-600"
              />
              <span>Include Color Key Legend in SVG</span>
            </label>

            <button
              onClick={() => triggerSvgDownload(false)}
              disabled={regions.length === 0 || isProcessing}
              className="w-full bg-indigo-600 hover:bg-indigo-700 disabled:bg-slate-300 text-white text-sm font-semibold py-2.5 px-4 rounded-xl shadow-sm transition-all flex items-center justify-center space-x-2"
            >
              <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-4l-4 4m0 0l-4-4m4 4V4" />
              </svg>
              <span>Export Printable SVG</span>
            </button>

            <button
              onClick={() => triggerSvgDownload(true)}
              disabled={regions.length === 0 || isProcessing}
              className="w-full bg-white hover:bg-slate-50 disabled:bg-slate-100 text-slate-800 border border-slate-300 text-sm font-semibold py-2.5 px-4 rounded-xl transition-all flex items-center justify-center space-x-2"
            >
              <span>Export Colored Reference SVG</span>
            </button>

            <button
              onClick={() =>
                handleCopyText(
                  buildStandaloneSvg({ colored: viewMode === 'colored', includeLegend: includeLegendInSvg }),
                  'full-svg'
                )
              }
              disabled={regions.length === 0 || isProcessing}
              className="w-full bg-slate-50 hover:bg-slate-100 disabled:bg-slate-100 text-slate-700 border border-slate-200 text-xs font-semibold py-2 px-3 rounded-xl transition-all flex items-center justify-center space-x-1.5"
            >
              <span>{copiedKey === 'full-svg' ? 'Copied Full SVG DOM!' : 'Copy Full 1-Path-Per-Region SVG'}</span>
            </button>

            <p className="text-[11px] text-slate-400 leading-relaxed">
              1-to-1 mapping: each numbered area is strictly 1 closed{' '}
              <code className="text-slate-600">&lt;path fill-rule=&quot;evenodd&quot;&gt;</code> with{' '}
              <code className="text-slate-600">0.5px</code> strokes and clean{' '}
              <code className="text-slate-600">&lt;text&gt;</code> numbers.
            </p>
          </div>

          {/* 4. Interactive Color Key Legend */}
          {palette.length > 0 && (
            <div className="bg-white rounded-2xl p-5 shadow-sm border border-slate-200">
              <div className="flex items-center justify-between mb-3">
                <h2 className="text-xs font-bold uppercase tracking-wider text-slate-400">
                  Color Key ({palette.length})
                </h2>
                {highlightedColorId && (
                  <button
                    onClick={() => setHighlightedColorId(null)}
                    className="text-[11px] text-indigo-600 hover:underline font-medium"
                  >
                    Clear filter
                  </button>
                )}
              </div>
              <div className="grid grid-cols-2 gap-2 max-h-60 overflow-y-auto pr-1">
                {palette.map((col) => {
                  const isHighlighted = highlightedColorId === col.id;
                  return (
                    <button
                      key={col.id}
                      onClick={() => setHighlightedColorId(isHighlighted ? null : col.id)}
                      className={`flex items-center space-x-2.5 p-2 rounded-xl border text-left transition-all ${
                        isHighlighted
                          ? 'border-indigo-600 bg-indigo-50/60 ring-1 ring-indigo-600'
                          : 'border-slate-200 hover:border-slate-300 bg-white'
                      }`}
                    >
                      <span
                        className="w-6 h-6 rounded-lg shrink-0 border border-slate-300 shadow-inner"
                        style={{ backgroundColor: col.hex }}
                      />
                      <div className="min-w-0">
                        <div className="text-xs font-bold text-slate-800 truncate">
                          #{col.id} {col.name}
                        </div>
                        <div className="text-[10px] text-slate-400 font-mono">
                          {col.hex.toUpperCase()} · {col.count} reg
                        </div>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>
          )}
        </aside>

        {/* Right Interactive Vector Viewport */}
        <section className="lg:col-span-8 flex flex-col bg-white rounded-2xl shadow-sm border border-slate-200 overflow-hidden">
          
          {/* Canvas Inspection Toolbar */}
          <div className="px-4 py-3 bg-slate-50 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center space-x-3">
              <span className="text-xs font-semibold text-slate-700">
                {regions.length} Numbered Areas (1 &lt;path&gt; each)
              </span>
              <label className="flex items-center space-x-1.5 text-xs font-medium text-slate-600 cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={showNumbers}
                  onChange={(e) => setShowNumbers(e.target.checked)}
                  className="rounded text-indigo-600 accent-indigo-600"
                />
                <span>Show Region Numbers</span>
              </label>
            </div>

            {viewMode === 'split' && (
              <div className="flex items-center space-x-2">
                <span className="text-xs font-medium text-slate-500">Split:</span>
                <input
                  type="range"
                  min="5"
                  max="95"
                  value={splitPercent}
                  onChange={(e) => setSplitPercent(Number(e.target.value))}
                  className="w-28 accent-indigo-600 cursor-pointer"
                />
              </div>
            )}

            {/* Zoom Controls */}
            <div className="flex items-center space-x-1.5">
              <button
                onClick={() => setZoom((z) => Math.max(0.5, +(z - 0.25).toFixed(2)))}
                className="px-2 py-1 text-xs font-bold bg-white border border-slate-200 rounded-lg hover:bg-slate-100"
                title="Zoom Out"
              >
                −
              </button>
              <span className="text-xs font-mono text-slate-600 w-12 text-center">
                {Math.round(zoom * 100)}%
              </span>
              <button
                onClick={() => setZoom((z) => Math.min(8, +(z + 0.25).toFixed(2)))}
                className="px-2 py-1 text-xs font-bold bg-white border border-slate-200 rounded-lg hover:bg-slate-100"
                title="Zoom In"
              >
                +
              </button>
              <button
                onClick={() => {
                  setZoom(1);
                  setPan({ x: 0, y: 0 });
                }}
                className="px-2.5 py-1 text-xs font-medium bg-white border border-slate-200 rounded-lg hover:bg-slate-100 text-slate-600"
              >
                Reset
              </button>
            </div>
          </div>

          {/* Interactive Pan & Zoom SVG Stage */}
          <div
            onMouseDown={handleMouseDown}
            onMouseMove={handleMouseMove}
            onMouseUp={handleMouseUp}
            onMouseLeave={handleMouseUp}
            onWheel={handleWheel}
            className="relative flex-1 min-h-[520px] bg-[radial-gradient(#cbd5e1_1px,transparent_1px)] [background-size:16px_16px] bg-slate-100/70 overflow-hidden flex items-center justify-center cursor-grab active:cursor-grabbing select-none"
          >
            {isProcessing && (
              <div className="absolute inset-0 bg-white/85 backdrop-blur-sm z-20 flex flex-col items-center justify-center space-y-3">
                <div className="w-10 h-10 border-4 border-indigo-600 border-t-transparent rounded-full animate-spin" />
                <p className="text-sm font-semibold text-slate-700">{progressMsg}</p>
              </div>
            )}

            {errorMsg && (
              <div className="bg-red-50 text-red-600 px-4 py-3 rounded-xl text-sm font-medium border border-red-200">
                {errorMsg}
              </div>
            )}

            {regions.length > 0 && (
              <div
                style={{
                  transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
                  transformOrigin: 'center center'
                }}
                className="transition-transform duration-75 ease-out shadow-xl bg-white"
              >
                <svg
                  xmlns="http://www.w3.org/2000/svg"
                  viewBox={`0 0 ${svgDimensions.width} ${svgDimensions.height}`}
                  width={svgDimensions.width}
                  height={svgDimensions.height}
                  className="block max-w-full h-auto"
                >
                  <defs>
                    <clipPath id="split-colored-clip">
                      <rect
                        x="0"
                        y="0"
                        width={(svgDimensions.width * splitPercent) / 100}
                        height={svgDimensions.height}
                      />
                    </clipPath>
                  </defs>

                  {/* Base Layer: Outline or Colored (1 <path> per numbered area) */}
                  <g id="preview-regions">
                    {regions.map((reg) => {
                      const pal = palette.find((p) => p.id === reg.colorId);
                      const isSelected = selectedRegionId === reg.id;
                      const isHovered = hoveredRegionId === reg.id;
                      const isDimmed =
                        highlightedColorId !== null && highlightedColorId !== reg.colorId;
                      let fill = '#ffffff';
                      if (viewMode === 'colored' && pal) {
                        fill = pal.hex;
                      } else if ((highlightedColorId === reg.colorId || isSelected) && pal) {
                        fill = pal.hex;
                      }

                      return (
                        <path
                          key={reg.id}
                          id={`region-${reg.id}`}
                          data-region-index={reg.id}
                          data-color-number={reg.colorId}
                          data-hex={pal ? pal.hex : '#ffffff'}
                          d={reg.pathSvg}
                          fill={fill}
                          fillRule="evenodd"
                          fillOpacity={isDimmed ? 0.25 : 1}
                          stroke={isSelected ? '#4f46e5' : isHovered ? '#0284c7' : '#333333'}
                          strokeWidth={isSelected ? '1.4' : isHovered ? '1.0' : '0.5'}
                          strokeLinejoin="round"
                          strokeLinecap="round"
                          onClick={(e) => {
                            e.stopPropagation();
                            setSelectedRegionId(reg.id);
                          }}
                          onMouseEnter={() => setHoveredRegionId(reg.id)}
                          onMouseLeave={() => setHoveredRegionId(null)}
                          className="cursor-pointer transition-colors duration-75"
                        />
                      );
                    })}
                  </g>

                  {/* Split Overlay Layer: Left side colored */}
                  {viewMode === 'split' && (
                    <g clipPath="url(#split-colored-clip)">
                      {regions.map((reg) => {
                        const pal = palette.find((p) => p.id === reg.colorId);
                        return (
                          <path
                            key={`split-${reg.id}`}
                            d={reg.pathSvg}
                            fill={pal ? pal.hex : '#ffffff'}
                            fillRule="evenodd"
                            stroke="#333333"
                            strokeWidth="0.5"
                            strokeLinejoin="round"
                            strokeLinecap="round"
                            className="pointer-events-none"
                          />
                        );
                      })}
                    </g>
                  )}

                  {/* Region Labels at Visual Center (NO white backing circles) */}
                  {showNumbers && (
                    <g id="preview-labels" className="pointer-events-none">
                      {regions.map((reg) => {
                        if (reg.area < 14) return null;
                        const fontSize = Math.max(5.5, Math.min(11, reg.inscribedRadius * 0.95));
                        const isDimmed =
                          highlightedColorId !== null && highlightedColorId !== reg.colorId;
                        return (
                          <text
                            key={`lbl-${reg.id}`}
                            x={reg.centroid.x}
                            y={reg.centroid.y}
                            fontSize={fontSize}
                            textAnchor="middle"
                            dominantBaseline="central"
                            fill="#222222"
                            opacity={isDimmed ? 0.2 : 1}
                            style={{
                              fontFamily: 'Arial, Helvetica, sans-serif',
                              fontWeight: 600
                            }}
                          >
                            {reg.colorId}
                          </text>
                        );
                      })}
                    </g>
                  )}

                  {/* Split Divider Line */}
                  {viewMode === 'split' && (
                    <line
                      x1={(svgDimensions.width * splitPercent) / 100}
                      y1="0"
                      x2={(svgDimensions.width * splitPercent) / 100}
                      y2={svgDimensions.height}
                      stroke="#4f46e5"
                      strokeWidth="1.5"
                      strokeDasharray="3 2"
                    />
                  )}
                </svg>
              </div>
            )}

            <div className="absolute bottom-3 left-3 bg-white/90 backdrop-blur-sm px-3 py-1.5 rounded-lg border border-slate-200 text-[11px] text-slate-500">
              Click any region to inspect its single &lt;path&gt; · Scroll to zoom · Drag to pan
            </div>
          </div>

          {/* Single-Shape Region & SVG Path Inspector */}
          {regions.length > 0 && (() => {
            const activeReg = regions.find((r) => r.id === selectedRegionId) || regions[0];
            const activePal = palette.find((p) => p.id === activeReg?.colorId);
            const pathMarkup = getSinglePathMarkup(activeReg);

            return (
              <div className="border-t border-slate-200 bg-slate-50/90 p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center space-x-2">
                    <span className="text-xs font-bold uppercase tracking-wider text-slate-500">
                      Single-Shape SVG Inspector
                    </span>
                    <span className="text-[11px] bg-indigo-100 text-indigo-700 font-semibold px-2 py-0.5 rounded-full">
                      1 Region = 1 &lt;path&gt;
                    </span>
                  </div>

                  {/* Quick Region Selector Pills */}
                  <div className="flex items-center space-x-1.5 overflow-x-auto max-w-full pb-1">
                    {regions.slice(0, 18).map((r) => {
                      const rPal = palette.find((p) => p.id === r.colorId);
                      const isSel = activeReg?.id === r.id;
                      return (
                        <button
                          key={r.id}
                          onClick={() => setSelectedRegionId(r.id)}
                          onMouseEnter={() => setHoveredRegionId(r.id)}
                          onMouseLeave={() => setHoveredRegionId(null)}
                          className={`px-2 py-1 rounded-lg text-[11px] font-semibold border flex items-center space-x-1 shrink-0 transition-all ${
                            isSel
                              ? 'bg-indigo-600 text-white border-indigo-600 shadow-sm'
                              : 'bg-white text-slate-700 border-slate-200 hover:border-slate-300'
                          }`}
                          title={`Region #${r.id} (Color #${r.colorId})`}
                        >
                          <span
                            className="w-2.5 h-2.5 rounded-full border border-black/20"
                            style={{ backgroundColor: rPal ? rPal.hex : '#fff' }}
                          />
                          <span>R{r.id}</span>
                          <span className={isSel ? 'text-indigo-200' : 'text-slate-400'}>
                            (#{r.colorId})
                          </span>
                        </button>
                      );
                    })}
                    {regions.length > 18 && (
                      <select
                        value={activeReg?.id || ''}
                        onChange={(e) => setSelectedRegionId(Number(e.target.value))}
                        className="text-xs bg-white border border-slate-200 rounded-lg px-2 py-1 text-slate-700 font-medium"
                      >
                        {regions.map((r) => (
                          <option key={r.id} value={r.id}>
                            Region #{r.id} (Color #{r.colorId})
                          </option>
                        ))}
                      </select>
                    )}
                  </div>
                </div>

                {activeReg && (
                  <div className="grid grid-cols-1 md:grid-cols-12 gap-3 items-center bg-white p-3 rounded-xl border border-slate-200">
                    {/* Isolated Single-Shape Preview Box */}
                    <div className="md:col-span-3 flex flex-col items-center justify-center bg-slate-50 rounded-lg border border-slate-200 p-2">
                      <svg
                        viewBox={`0 0 ${svgDimensions.width} ${svgDimensions.height}`}
                        className="w-24 h-20 object-contain"
                      >
                        <path
                          d={activeReg.pathSvg}
                          fill={activePal ? activePal.hex : '#ffffff'}
                          fillRule="evenodd"
                          stroke="#333333"
                          strokeWidth="1.5"
                          strokeLinejoin="round"
                        />
                        {showNumbers && activeReg.area >= 14 && (
                          <text
                            x={activeReg.centroid.x}
                            y={activeReg.centroid.y}
                            fontSize={Math.max(12, Math.min(24, activeReg.inscribedRadius * 1.1))}
                            textAnchor="middle"
                            dominantBaseline="central"
                            fill="#222222"
                            fontFamily="Arial, Helvetica, sans-serif"
                            fontWeight="700"
                          >
                            {activeReg.colorId}
                          </text>
                        )}
                      </svg>
                      <span className="text-[10px] font-semibold text-slate-500 mt-1">
                        id=&quot;region-{activeReg.id}&quot; · #{activeReg.colorId} ({activeReg.area} px²)
                      </span>
                    </div>

                    {/* Exact <path> Markup & Single-Shape Actions */}
                    <div className="md:col-span-9 space-y-2">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="text-xs font-semibold text-slate-700 flex items-center space-x-2">
                          <span
                            className="w-3.5 h-3.5 rounded border border-slate-300 inline-block"
                            style={{ backgroundColor: activePal ? activePal.hex : '#ffffff' }}
                          />
                          <span>
                            Region #{activeReg.id} → Color #{activeReg.colorId}{' '}
                            {activePal ? `(${activePal.name}, ${activePal.hex.toUpperCase()})` : ''}
                          </span>
                        </div>

                        <div className="flex flex-wrap items-center gap-1.5">
                          <button
                            onClick={() => handleCopyText(pathMarkup, 'path-markup')}
                            className="px-2.5 py-1 text-[11px] font-semibold bg-slate-100 hover:bg-slate-200 text-slate-700 rounded-lg border border-slate-200 transition-colors"
                          >
                            {copiedKey === 'path-markup' ? 'Copied <path>!' : 'Copy <path>'}
                          </button>
                          <button
                            onClick={() => triggerSingleRegionDownload(activeReg, false)}
                            className="px-2.5 py-1 text-[11px] font-semibold bg-white hover:bg-slate-50 text-slate-700 rounded-lg border border-slate-300 transition-colors"
                          >
                            Download Outline .SVG
                          </button>
                          <button
                            onClick={() => triggerSingleRegionDownload(activeReg, true)}
                            className="px-2.5 py-1 text-[11px] font-semibold bg-indigo-600 hover:bg-indigo-700 text-white rounded-lg shadow-sm transition-colors"
                          >
                            Download Colored .SVG
                          </button>
                        </div>
                      </div>

                      <pre className="text-[11px] font-mono bg-slate-900 text-emerald-300 p-2.5 rounded-lg overflow-x-auto max-h-20 whitespace-pre-wrap break-all select-all">
                        {pathMarkup}
                      </pre>
                    </div>
                  </div>
                )}
              </div>
            );
          })()}
        </section>
      </main>
    </div>
  );
}