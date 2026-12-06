/**
 * Fetches all Soccer fixtures on goka.ng BetConstruct that offer
 * First 10 Minutes (00:00 - 09:59) Corners: Under(1.5),
 * enriched with FT Corners line, 1X2 odds, and Goals O/U 2.5 odds.
 *
 * Usage: node bc_fetch.js [days_ahead]
 * Outputs JSON array to stdout.
 */

const WS_URL = 'wss://eu-swarm-newm.betconstruct.com/';
const SITE_ID = 18778256;
const MARKET_10M = 'First10Minutes(00:00\u201309:59)Corners';

function createSwarmClient() {
    return new Promise((resolve, reject) => {
        const ws = new WebSocket(WS_URL);
        const pending = new Map();
        let reqId = 1;

        ws.addEventListener('open', () => {
            function send(command, params = {}) {
                return new Promise((res, rej) => {
                    const rid = `r_${reqId++}`;
                    const timer = setTimeout(() => {
                        pending.delete(rid);
                        rej(new Error(`Timeout for ${command}`));
                    }, 30000);
                    pending.set(rid, {
                        resolve: (data) => { clearTimeout(timer); res(data); },
                        reject: (err) => { clearTimeout(timer); rej(err); }
                    });
                    ws.send(JSON.stringify({ command, params, rid }));
                });
            }
            resolve({ ws, send, close: () => ws.close() });
        });

        ws.addEventListener('message', (ev) => {
            try {
                const msg = JSON.parse(ev.data);
                if (msg.rid && pending.has(msg.rid)) {
                    const p = pending.get(msg.rid);
                    pending.delete(msg.rid);
                    if (msg.code && msg.code !== 0) p.reject(new Error(`Swarm error ${msg.code}`));
                    else p.resolve(msg.data);
                }
            } catch {}
        });

        ws.addEventListener('error', reject);
    });
}

async function main() {
    const daysAhead = Number(process.argv[2] || 3);
    const nowSec = Math.floor(Date.now() / 1000);
    const maxSec = nowSec + daysAhead * 86400;

    const client = await createSwarmClient();
    try {
        await client.send('request_session', {
            language: 'eng',
            site_id: SITE_ID,
            source: 6
        });

        // Step 1: Get all prematch Soccer games that have First 10 Minutes Corners
        const resp10m = await client.send('get', {
            source: 'betting',
            what: {
                sport: ['id', 'name'],
                region: ['id', 'name'],
                competition: ['id', 'name'],
                game: ['id', 'team1_name', 'team2_name', 'start_ts', 'is_live', 'type'],
                market: ['id', 'name', 'type', 'base'],
                event: ['id', 'name', 'type_1', 'base', 'price']
            },
            where: {
                sport: { alias: 'Soccer' },
                game: {
                    is_live: 0,
                    start_ts: { '@gte': nowSec - 300, '@lte': maxSec }
                },
                market: { type: MARKET_10M }
            }
        });

        const fixtures = new Map();
        const sports = resp10m?.data?.sport || {};
        for (const sp of Object.values(sports)) {
            for (const reg of Object.values(sp.region || {})) {
                for (const comp of Object.values(reg.competition || {})) {
                    for (const g of Object.values(comp.game || {})) {
                        const f = {
                            game_id: g.id,
                            home: (g.team1_name || '').trim(),
                            away: (g.team2_name || '').trim(),
                            start_ts: g.start_ts,
                            kickoff_utc: g.start_ts ? new Date(g.start_ts * 1000).toISOString() : '',
                            region: reg.name || '',
                            competition: comp.name || '',
                            u15_odds: null,
                            o15_odds: null,
                            u05_odds: null,
                            o05_odds: null,
                            ft_corners_line: null,
                            ft_corners_u_odds: null,
                            ft_corners_o_odds: null,
                            w1_odds: null,
                            x_odds: null,
                            w2_odds: null,
                            goals_u25_odds: null,
                            goals_o25_odds: null
                        };
                        for (const m of Object.values(g.market || {})) {
                            for (const e of Object.values(m.event || {})) {
                                const base = Number(e.base ?? m.base);
                                const t1 = (e.type_1 || e.name || '').toLowerCase();
                                if (base === 1.5 && t1.includes('under')) f.u15_odds = e.price;
                                else if (base === 1.5 && t1.includes('over')) f.o15_odds = e.price;
                                else if (base === 0.5 && t1.includes('under')) f.u05_odds = e.price;
                                else if (base === 0.5 && t1.includes('over')) f.o05_odds = e.price;
                            }
                        }
                        if (f.u15_odds !== null) {
                            fixtures.set(g.id, f);
                        }
                    }
                }
            }
        }

        const gameIds = Array.from(fixtures.keys());
        if (gameIds.length > 0) {
            // Step 2: Enrich with FT Corners, 1X2, and Total Goals in chunks of 60
            for (let i = 0; i < gameIds.length; i += 60) {
                const chunk = gameIds.slice(i, i + 60);
                const enrichResp = await client.send('get', {
                    source: 'betting',
                    what: {
                        game: ['id'],
                        market: ['id', 'type', 'market_type', 'base', 'name'],
                        event: ['id', 'type_1', 'name', 'base', 'price']
                    },
                    where: {
                        game: { id: { '@in': chunk } },
                        market: { type: { '@in': ['P1XP2', 'OverUnder', 'CornersOverUnder'] } }
                    }
                });

                const gMap = enrichResp?.data?.game || {};
                for (const g of Object.values(gMap)) {
                    const f = fixtures.get(g.id);
                    if (!f) continue;
                    let bestCornerDiff = 999;

                    for (const m of Object.values(g.market || {})) {
                        const mtype = m.type || m.market_type || '';
                        const evs = Object.values(m.event || {});

                        if (mtype === 'P1XP2') {
                            for (const e of evs) {
                                const t1 = (e.type_1 || '').toUpperCase();
                                if (t1 === 'W1') f.w1_odds = e.price;
                                else if (t1 === 'X') f.x_odds = e.price;
                                else if (t1 === 'W2') f.w2_odds = e.price;
                            }
                        } else if (mtype === 'OverUnder') {
                            const base = Number(m.base);
                            if (base === 2.5) {
                                for (const e of evs) {
                                    const t1 = (e.type_1 || e.name || '').toLowerCase();
                                    if (t1.includes('under')) f.goals_u25_odds = e.price;
                                    else if (t1.includes('over')) f.goals_o25_odds = e.price;
                                }
                            }
                        } else if (mtype === 'CornersOverUnder') {
                            let u = null, o = null;
                            const base = Number(m.base);
                            for (const e of evs) {
                                const t1 = (e.type_1 || e.name || '').toLowerCase();
                                if (t1.includes('under')) u = e.price;
                                else if (t1.includes('over')) o = e.price;
                            }
                            if (u && o && !Number.isNaN(base)) {
                                const diff = Math.abs(u - o);
                                if (diff < bestCornerDiff) {
                                    bestCornerDiff = diff;
                                    f.ft_corners_line = base;
                                    f.ft_corners_u_odds = u;
                                    f.ft_corners_o_odds = o;
                                }
                            }
                        }
                    }
                }
            }
        }

        const out = Array.from(fixtures.values()).sort((a, b) => a.start_ts - b.start_ts);
        process.stdout.write(JSON.stringify(out));
    } finally {
        client.close();
    }
}

main().catch((err) => {
    console.error(err);
    process.exit(1);
});
