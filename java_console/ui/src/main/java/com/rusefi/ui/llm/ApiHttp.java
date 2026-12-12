package com.rusefi.ui.llm;

import org.json.simple.JSONObject;

import java.io.*;
import java.net.ConnectException;
import java.net.HttpURLConnection;
import java.net.SocketTimeoutException;
import java.net.UnknownHostException;
import java.nio.charset.StandardCharsets;
import java.util.LinkedHashMap;
import java.util.Map;

import static com.rusefi.ui.llm.ChatGptClient.Cancellation;

/**
 * HTTP for API connections: API keys travel in request headers, never in URLs, and redirects are not followed so a
 * key never reaches another host. Error replies are reduced to the provider's own error message, with any header
 * value (the key) removed from it.
 */
final class ApiHttp {
    // Never log keys, prompts, reply text or tool arguments; URLs, sizes and status codes only.
    private static final com.devexperts.logging.Logging log = com.devexperts.logging.Logging.getLogging(ApiHttp.class);
    static final int MAX_JSON_CHARS = 4 * 1024 * 1024;

    private ApiHttp() { }

    static final class Request {
        final String method;
        final String url;
        final Map<String, String> headers = new LinkedHashMap<>();
        final String body;
        /** Names the service in error messages, e.g. "Anthropic". */
        final String service;
        int readTimeoutMillis = 60_000;

        Request(String method, String url, String body, String service) {
            this.method = method;
            this.url = url;
            this.body = body;
            this.service = service;
        }

        Request header(String name, String value) {
            headers.put(name, value);
            return this;
        }
    }

    interface Http {
        /** The reply body for a 2xx status; other statuses throw an {@link IOException} the UI may show. */
        Reader request(Request request, Cancellation cancellation) throws Exception;
    }

    /** Reads a whole JSON object reply, bounded. */
    static JSONObject json(Http http, Request request, Cancellation cancellation) throws Exception {
        try (Reader reader = http.request(request, cancellation)) {
            StringBuilder text = new StringBuilder();
            char[] buffer = new char[4096];
            int count;
            while ((count = reader.read(buffer)) != -1) {
                cancellation.check();
                text.append(buffer, 0, count);
                if (text.length() > MAX_JSON_CHARS) { throw new IOException(request.service + " reply was too large."); }
            }
            try {
                return ChatGptClient.parseObject(text.toString());
            } catch (IOException e) {
                throw new IOException(request.service + " returned an invalid JSON reply.");
            }
        }
    }

    /** The provider's error message from an error body, without credentials; empty when there is none. */
    static String errorMessage(String body, Map<String, String> headers) {
        String message = "";
        try {
            JSONObject json = ChatGptClient.parseObject(body);
            Object error = json.get("error");
            if (error instanceof JSONObject) {
                message = ChatGptClient.string((JSONObject) error, "message");
            } else if (error instanceof String) {
                message = (String) error;
            } else {
                message = ChatGptClient.string(json, "message");
            }
        } catch (IOException ignored) {
            // not JSON: plain-text replies from proxies are not shown, they may echo the request
        }
        for (String value : headers.values()) {
            // the key itself, and the part after "Bearer "
            for (String secret : value.split(" ")) {
                if (secret.length() >= 8) { message = message.replace(secret, "***"); }
            }
        }
        message = message.replaceAll("[\\p{Cntrl}]+", " ").trim();
        return message.length() > 300 ? message.substring(0, 300) + "..." : message;
    }

    static final class UrlConnectionHttp implements Http {
        @Override public Reader request(Request request, Cancellation cancellation) throws Exception {
            cancellation.check();
            HttpURLConnection connection;
            try {
                connection = (HttpURLConnection) java.net.URI.create(request.url).toURL().openConnection();
            } catch (IOException | IllegalArgumentException e) {
                throw new IOException(request.service + " address is not usable.");
            }
            cancellation.connection = connection;
            try {
                cancellation.check();
                connection.setInstanceFollowRedirects(false);
                connection.setConnectTimeout(15000);
                connection.setReadTimeout(request.readTimeoutMillis);
                connection.setRequestMethod(request.method);
                connection.setRequestProperty("Accept", "application/json, text/event-stream, application/x-ndjson");
                for (Map.Entry<String, String> header : request.headers.entrySet()) {
                    connection.setRequestProperty(header.getKey(), header.getValue());
                }
                if (request.body != null) {
                    connection.setDoOutput(true);
                    connection.setRequestProperty("Content-Type", "application/json");
                    byte[] bytes = request.body.getBytes(StandardCharsets.UTF_8);
                    connection.setFixedLengthStreamingMode(bytes.length);
                    try (OutputStream out = connection.getOutputStream()) { out.write(bytes); }
                }
                int status = connection.getResponseCode();
                log.info(request.method + " " + request.url + ": HTTP " + status);
                if (status < 200 || status >= 300) {
                    throw failure(request, status, readError(connection));
                }
                return new FilterReader(new InputStreamReader(connection.getInputStream(), StandardCharsets.UTF_8)) {
                    @Override public void close() throws IOException {
                        try { super.close(); }
                        finally { connection.disconnect(); cancellation.connection = null; }
                    }
                };
            } catch (ConnectException | UnknownHostException e) {
                cleanup(connection, cancellation);
                throw new IOException("Could not reach " + request.service + " at " + ApiConnection.host(request.url)
                        + ". Check the address and that the server is running.");
            } catch (SocketTimeoutException e) {
                cleanup(connection, cancellation);
                throw new IOException(request.service + " did not answer in time. Try again or choose a smaller model.");
            } catch (Exception e) {
                cleanup(connection, cancellation);
                throw e;
            }
        }

        private static void cleanup(HttpURLConnection connection, Cancellation cancellation) {
            connection.disconnect();
            cancellation.connection = null;
        }

        private static String readError(HttpURLConnection connection) {
            InputStream stream = connection.getErrorStream();
            if (stream == null) { return ""; }
            try (Reader reader = new InputStreamReader(stream, StandardCharsets.UTF_8)) {
                char[] buffer = new char[16 * 1024];
                int total = 0;
                int count;
                while (total < buffer.length && (count = reader.read(buffer, total, buffer.length - total)) != -1) {
                    total += count;
                }
                return new String(buffer, 0, total);
            } catch (IOException e) {
                return "";
            }
        }
    }

    /** The exception for an HTTP error status; rejected keys become {@link ChatGptClient.AuthRequiredException}. */
    static IOException failure(Request request, int status, String body) {
        String detail = errorMessage(body, request.headers);
        String message = request.service + " request failed (HTTP " + status + ")" + (detail.isEmpty() ? "." : ": " + detail);
        if (status == 401 || body.contains("API_KEY_INVALID")) {
            return new ChatGptClient.AuthRequiredException(message + " Edit the connection and enter a valid API key.");
        }
        if (status == 429) {
            return new IOException(message + " Wait a moment or check the account's usage limits.");
        }
        return new IOException(message);
    }
}
