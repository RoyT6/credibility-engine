/**
 * ViewerDBX Credibility Learning Scheduler
 * Cloudflare Worker for 48-hour automated learning
 *
 * VERSION: 1.0
 * CREATED: 2026-01-17
 */

// External data sources
const EXTERNAL_SOURCES = {
  flixpatrol: 'https://flixpatrol.com/top10/streaming/united-states/',
  imdb_popular: 'https://www.imdb.com/chart/tvmeter/',
};

// Genre correction factors (from SELF_LEARNING_ALGO)
const GENRE_CORRECTIONS = {
  anime: 0.65,
  western_animation: 0.75,
  prestige_drama: 1.40,
  reality: 1.10,
  documentary: 1.15,
  comedy: 1.00,
  action: 1.00,
  horror: 1.00,
  sci_fi: 1.00,
};

/**
 * Main worker handler
 */
export default {
  /**
   * Scheduled cron trigger (every 48 hours)
   */
  async scheduled(event, env, ctx) {
    console.log('Credibility Learning Scheduler triggered at:', new Date().toISOString());

    try {
      const result = await runLearningCycle(env);
      console.log('Learning cycle completed:', result);

      // Store result in KV
      await env.CREDIBILITY_STATE.put('last_run', JSON.stringify({
        timestamp: new Date().toISOString(),
        success: result.success,
        overlap_pct: result.metrics?.overlap_pct || 0,
        adjustments: result.adjustments_count || 0,
      }));

      // Optional: Send webhook notification
      if (env.WEBHOOK_URL) {
        await sendWebhook(env.WEBHOOK_URL, result);
      }

    } catch (error) {
      console.error('Learning cycle failed:', error);

      await env.CREDIBILITY_STATE.put('last_error', JSON.stringify({
        timestamp: new Date().toISOString(),
        error: error.message,
      }));
    }
  },

  /**
   * HTTP request handler (for manual triggers and status)
   */
  async fetch(request, env, ctx) {
    const url = new URL(request.url);

    // Status endpoint
    if (url.pathname === '/status') {
      const lastRun = await env.CREDIBILITY_STATE.get('last_run');
      const lastError = await env.CREDIBILITY_STATE.get('last_error');
      const weights = await env.CREDIBILITY_STATE.get('learned_weights');

      return new Response(JSON.stringify({
        status: 'operational',
        version: env.VERSION,
        last_run: lastRun ? JSON.parse(lastRun) : null,
        last_error: lastError ? JSON.parse(lastError) : null,
        current_weights: weights ? JSON.parse(weights) : GENRE_CORRECTIONS,
      }, null, 2), {
        headers: { 'Content-Type': 'application/json' },
      });
    }

    // Manual trigger endpoint (requires auth)
    if (url.pathname === '/run' && request.method === 'POST') {
      const authHeader = request.headers.get('Authorization');
      if (!authHeader || authHeader !== `Bearer ${env.API_SECRET}`) {
        return new Response('Unauthorized', { status: 401 });
      }

      ctx.waitUntil(runLearningCycle(env));
      return new Response(JSON.stringify({ message: 'Learning cycle triggered' }), {
        headers: { 'Content-Type': 'application/json' },
      });
    }

    // Weights endpoint
    if (url.pathname === '/weights') {
      const weights = await env.CREDIBILITY_STATE.get('learned_weights');
      return new Response(weights || JSON.stringify(GENRE_CORRECTIONS), {
        headers: { 'Content-Type': 'application/json' },
      });
    }

    // Health check
    if (url.pathname === '/health') {
      return new Response('OK');
    }

    return new Response('ViewerDBX Credibility Scheduler\n\nEndpoints:\n- /status\n- /weights\n- /health\n- POST /run (requires auth)', {
      headers: { 'Content-Type': 'text/plain' },
    });
  },
};

/**
 * Run the learning cycle
 */
async function runLearningCycle(env) {
  console.log('Starting learning cycle...');

  // Step 1: Fetch external data (FlixPatrol via scraping or cached)
  let externalData;
  try {
    externalData = await fetchExternalData(env);
  } catch (error) {
    console.error('Failed to fetch external data:', error);
    // Use cached data from R2
    externalData = await loadCachedData(env);
  }

  // Step 2: Load ViewerDBX rankings from R2
  const viewerDBXData = await loadViewerDBXData(env);

  // Step 3: Calculate overlap metrics
  const metrics = calculateOverlapMetrics(viewerDBXData, externalData);

  // Step 4: Calculate weight adjustments
  const adjustments = calculateWeightAdjustments(viewerDBXData, externalData);

  // Step 5: Update learned weights
  await updateLearnedWeights(env, adjustments);

  // Step 6: Store learning history
  await storeHistory(env, { metrics, adjustments });

  return {
    success: true,
    metrics,
    adjustments_count: Object.keys(adjustments).filter(k => Math.abs(adjustments[k].adjustment) > 0.01).length,
    timestamp: new Date().toISOString(),
  };
}

/**
 * Fetch external data
 */
async function fetchExternalData(env) {
  // Try to fetch from FlixPatrol API
  if (env.FLIXPATROL_API_KEY) {
    try {
      const response = await fetch('https://flixpatrol.com/api/top10/us', {
        headers: {
          'Authorization': `Basic ${env.FLIXPATROL_API_KEY}`,
          'Accept': 'application/json',
        },
      });
      if (response.ok) {
        return await response.json();
      }
    } catch (e) {
      console.log('FlixPatrol API failed, using cached data');
    }
  }

  // Fallback to cached data
  return loadCachedData(env);
}

/**
 * Load cached external data from R2
 */
async function loadCachedData(env) {
  try {
    const object = await env.CREDIBILITY_BUCKET.get('external/flixpatrol_top100_tv.json');
    if (object) {
      return JSON.parse(await object.text());
    }
  } catch (e) {
    console.error('Failed to load cached data:', e);
  }
  return [];
}

/**
 * Load ViewerDBX data from R2
 */
async function loadViewerDBXData(env) {
  try {
    const object = await env.CREDIBILITY_BUCKET.get('viewerdbx/viewerdbx_top100_tv.json');
    if (object) {
      return JSON.parse(await object.text());
    }
  } catch (e) {
    console.error('Failed to load ViewerDBX data:', e);
  }
  return [];
}

/**
 * Calculate overlap metrics
 */
function calculateOverlapMetrics(viewerDBX, external) {
  const vdbxTitles = new Set(viewerDBX.map(item => normalizeTitle(item.title || '')));
  const extTitles = new Set(external.map(item => normalizeTitle(item.title || '')));

  const intersection = new Set([...vdbxTitles].filter(x => extTitles.has(x)));
  const union = new Set([...vdbxTitles, ...extTitles]);

  return {
    overlap_count: intersection.size,
    overlap_pct: extTitles.size > 0 ? (intersection.size / extTitles.size * 100).toFixed(2) : 0,
    jaccard: union.size > 0 ? (intersection.size / union.size).toFixed(4) : 0,
    viewerdbx_count: vdbxTitles.size,
    external_count: extTitles.size,
  };
}

/**
 * Calculate weight adjustments
 */
function calculateWeightAdjustments(viewerDBX, external) {
  const adjustments = {};
  const learningRate = 0.05;
  const maxAdj = 0.15;

  // Simplified genre detection
  const genrePatterns = {
    anime: /anime|leveling|demon|jujutsu|attack on titan|one piece/i,
    western_animation: /animated|cartoon|pixar|dreamworks|x-men|marvel|dc/i,
    prestige_drama: /hbo|limited|miniseries|drama/i,
    reality: /reality|competition|cooking|dating/i,
  };

  // Count genres
  const vdbxGenres = {};
  const extGenres = {};

  for (const item of viewerDBX.slice(0, 100)) {
    const title = item.title || '';
    for (const [genre, pattern] of Object.entries(genrePatterns)) {
      if (pattern.test(title)) {
        vdbxGenres[genre] = (vdbxGenres[genre] || 0) + 1;
      }
    }
  }

  for (const item of external.slice(0, 100)) {
    const title = item.title || '';
    for (const [genre, pattern] of Object.entries(genrePatterns)) {
      if (pattern.test(title)) {
        extGenres[genre] = (extGenres[genre] || 0) + 1;
      }
    }
  }

  // Calculate adjustments
  for (const genre of Object.keys(GENRE_CORRECTIONS)) {
    const vdbxCount = vdbxGenres[genre] || 0;
    const extCount = extGenres[genre] || 1;
    const ratio = vdbxCount / extCount;

    let adj = 0;
    if (ratio > 1.5) {
      adj = -Math.min(learningRate * (ratio - 1), maxAdj);
    } else if (ratio < 0.5) {
      adj = Math.min(learningRate * (1 - ratio), maxAdj);
    }

    const currentWeight = GENRE_CORRECTIONS[genre];
    const newWeight = Math.max(0.3, Math.min(2.0, currentWeight + adj));

    adjustments[genre] = {
      current: currentWeight,
      adjustment: parseFloat(adj.toFixed(4)),
      new: parseFloat(newWeight.toFixed(4)),
      bias_ratio: parseFloat(ratio.toFixed(2)),
    };
  }

  return adjustments;
}

/**
 * Update learned weights in KV
 */
async function updateLearnedWeights(env, adjustments) {
  const weights = {};
  for (const [genre, adj] of Object.entries(adjustments)) {
    weights[genre] = adj.new;
  }

  await env.CREDIBILITY_STATE.put('learned_weights', JSON.stringify(weights));
  console.log('Weights updated:', weights);
}

/**
 * Store learning history
 */
async function storeHistory(env, data) {
  const historyKey = `history/${new Date().toISOString().split('T')[0]}`;
  await env.CREDIBILITY_STATE.put(historyKey, JSON.stringify({
    ...data,
    timestamp: new Date().toISOString(),
  }));
}

/**
 * Send webhook notification
 */
async function sendWebhook(url, data) {
  try {
    await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        event: 'credibility_learning_complete',
        ...data,
      }),
    });
  } catch (e) {
    console.error('Webhook failed:', e);
  }
}

/**
 * Normalize title for matching
 */
function normalizeTitle(title) {
  return title.toLowerCase()
    .replace(/['":;,.-]/g, '')
    .replace(/season \d+/g, '')
    .replace(/s\d+$/g, '')
    .trim();
}
