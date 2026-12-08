
// ==================================================
// AI SMART BUS - MAIN FRONTEND CONFIGURATION
// ==================================================


// ==================================================
// FASTAPI BACKEND
// ==================================================

const API = (
    window.location.hostname === 'localhost' ||
    window.location.hostname === '127.0.0.1'
)
    ? 'http://127.0.0.1:8000'
    : window.location.origin;


// ==================================================
// SUPABASE CONFIGURATION
// ==================================================

const SUPABASE_URL =
    'https://pmicfyopdwpakktvxojm.supabase.co';

const SUPABASE_KEY =
    'sb_publishable_DxTLPTURs-8HR0Mzk7Ttpg_bCAd9M4g';


// ==================================================
// ADMIN SESSION
// ==================================================

const ACCESS_TOKEN_KEY = 'smartbus_admin_access_token';
const REFRESH_TOKEN_KEY = 'smartbus_admin_refresh_token';
const USER_ID_KEY = 'smartbus_admin_user_id';

function getAccessToken() {
    return sessionStorage.getItem(ACCESS_TOKEN_KEY);
}

function getRefreshToken() {
    return sessionStorage.getItem(REFRESH_TOKEN_KEY);
}

function getAdminUserId() {
    return sessionStorage.getItem(USER_ID_KEY);
}

if (!getAccessToken() || !getAdminUserId()) {
    window.location.replace('login.html');
}


// ==================================================
// DOM HELPER
// ==================================================

const $ = selector =>
    document.querySelector(selector);


// ==================================================
// HTML SECURITY HELPER
// ==================================================

const esc = value =>
    String(value ?? '').replace(/[&<>'"]/g, char => ({
        '&': '&amp;',
        '<': '&lt;',
        '>': '&gt;',
        "'": '&#39;',
        '"': '&quot;'
    }[char]));


// ==================================================
// DATE FORMATTER
// ==================================================

const fmt = value =>
    value
        ? new Date(value).toLocaleString()
        : '—';


// ==================================================
// INCIDENT TYPE FORMATTER
// ==================================================

const typeLabel = type =>
    String(type || '')
        .replaceAll('_', ' ')
        .replace(/\b\w/g, char => char.toUpperCase());


// ==================================================
// PHOTO URL HELPER
// ==================================================

const photoUrl = path =>
    path
        ? (path.startsWith('http') ? path : API + path)
        : '';


// ==================================================
// FASTAPI REQUEST HELPER
// ==================================================

async function api(path, options = {}) {

    const response = await fetch(
        API + path,
        options
    );

    if (!response.ok) {
        throw new Error(
            `Backend error ${response.status}: ${await response.text()}`
        );
    }

    return response.json();
}


// ==================================================
// SUPABASE TOKEN REFRESH
// ==================================================

// Prevent multiple simultaneous refresh requests.

let refreshPromise = null;

async function refreshSupabaseSession() {

    if (refreshPromise) {
        return refreshPromise;
    }

    refreshPromise = (async () => {

        const refreshToken = getRefreshToken();

        if (!refreshToken) {
            throw new Error(
                'No Supabase refresh token found. Please sign in again.'
            );
        }

        const response = await fetch(
            `${SUPABASE_URL}/auth/v1/token?grant_type=refresh_token`,
            {
                method: 'POST',

                headers: {
                    apikey: SUPABASE_KEY,
                    'Content-Type': 'application/json'
                },

                body: JSON.stringify({
                    refresh_token: refreshToken
                })
            }
        );

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.message ||
                data.msg ||
                data.error_description ||
                'Supabase session refresh failed.'
            );
        }

        if (!data.access_token || !data.refresh_token) {
            throw new Error(
                'Supabase did not return a valid refreshed session.'
            );
        }

        // Save the new session.

        sessionStorage.setItem(
            ACCESS_TOKEN_KEY,
            data.access_token
        );

        sessionStorage.setItem(
            REFRESH_TOKEN_KEY,
            data.refresh_token
        );

        if (data.user && data.user.id) {
            sessionStorage.setItem(
                USER_ID_KEY,
                data.user.id
            );
        }

        console.log('Supabase session refreshed successfully.');

        return data.access_token;

    })();

    try {
        return await refreshPromise;
    } finally {
        refreshPromise = null;
    }
}


// ==================================================
// SUPABASE REST REQUEST HELPER
// ==================================================

async function supabaseApi(path, options = {}) {

    if (!getAccessToken()) {
        throw new Error('Admin authentication required.');
    }

    async function sendRequest(token) {

        return fetch(
            `${SUPABASE_URL}/rest/v1/${path}`,
            {
                ...options,

                headers: {
                    apikey: SUPABASE_KEY,
                    Authorization: `Bearer ${token}`,
                    'Content-Type': 'application/json',
                    ...(options.headers || {})
                }
            }
        );
    }

    // First request.

    let response = await sendRequest(getAccessToken());

    // If the access token expired, refresh and retry once.

    if (response.status === 401) {

        console.warn(
            'Supabase returned 401. Attempting token refresh...'
        );

        try {

            const newAccessToken =
                await refreshSupabaseSession();

            response = await sendRequest(newAccessToken);

        } catch (error) {

            console.error(
                'Supabase authentication refresh failed:',
                error
            );

            throw new Error(
                'Your admin session has expired. Please sign in again.'
            );
        }
    }

    if (!response.ok) {

        const errorText = await response.text();

        throw new Error(
            `Supabase error ${response.status}: ${errorText}`
        );
    }

    if (response.status === 204) {
        return null;
    }

    return response.json();
}


// ==================================================
// GET ALL REGISTERED BUSES
// ==================================================

async function getRegisteredBuses() {

    return supabaseApi(
        'buses?select=id,bus_number,bus_name&order=bus_number.asc'
    );
}


// ==================================================
// GET GPS HISTORY
// ==================================================

async function getBusGpsLocations(limit = 5000) {

    const safeLimit = Math.max(
        1,
        Math.min(Number(limit) || 5000, 10000)
    );

    return supabaseApi(
        `gps_locations?select=bus_id,latitude,longitude,accuracy,recorded_at&order=recorded_at.desc&limit=${safeLimit}`
    );
}


// ==================================================
// GET LATEST GPS FOR EACH BUS
// ==================================================

function getLatestGpsByBus(locations) {

    const latest = new Map();

    for (const location of locations) {

        if (
            location.bus_id &&
            !latest.has(location.bus_id)
        ) {
            latest.set(
                location.bus_id,
                location
            );
        }
    }

    return latest;
}


// ==================================================
// BUS STATUS HELPER
// ==================================================

function getBusStatus(recordedAt, seconds = 30) {

    if (!recordedAt) {
        return 'OFFLINE';
    }

    const timestamp = new Date(recordedAt).getTime();

    if (!Number.isFinite(timestamp)) {
        return 'OFFLINE';
    }

    const age = Date.now() - timestamp;

    return age >= 0 && age <= seconds * 1000
        ? 'ACTIVE'
        : 'OFFLINE';
}


// ==================================================
// PHOTO LINK HELPER
// ==================================================

function photoLink(src, type = 'Detection', id = '') {

    if (!src) {
        return '<span class="muted">No photo</span>';
    }

    const fullPhotoUrl = photoUrl(src);

    const url = encodeURIComponent(fullPhotoUrl);

    return `
        <a
            href="photo.html?src=${url}&type=${encodeURIComponent(type)}&id=${encodeURIComponent(id)}"
            title="Open full photo"
        >
            <img
                class="thumb"
                src="${esc(fullPhotoUrl)}"
                alt="${esc(type)}"
            >
        </a>
    `;
}


// ==================================================
// SIDEBAR NAVIGATION
// ==================================================

function nav(active) {

    document.querySelectorAll('.nav a').forEach(link => {

        link.classList.toggle(
            'active',
            link.dataset.page === active
        );

    });
}


// ==================================================
// ADMIN LOGOUT
// ==================================================

function adminLogout() {

    sessionStorage.removeItem(ACCESS_TOKEN_KEY);
    sessionStorage.removeItem(REFRESH_TOKEN_KEY);
    sessionStorage.removeItem(USER_ID_KEY);
    sessionStorage.removeItem('smartbus_admin_role');

    window.location.replace('login.html');
}


// ==================================================
// GLOBAL FUNCTION EXPOSURE
// ==================================================

window.api = api;

window.supabaseApi = supabaseApi;

window.refreshSupabaseSession = refreshSupabaseSession;

window.getRegisteredBuses = getRegisteredBuses;

window.getBusGpsLocations = getBusGpsLocations;

window.getLatestGpsByBus = getLatestGpsByBus;

window.getBusStatus = getBusStatus;

window.photoLink = photoLink;

window.adminLogout = adminLogout;

window.nav = nav;

window.typeLabel = typeLabel;

window.fmt = fmt;

window.esc = esc;

window.photoUrl = photoUrl;
