package com.rusefi.ui.llm;

import org.json.simple.JSONArray;
import org.json.simple.JSONObject;

import java.io.IOException;
import java.io.Reader;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.function.Consumer;

import static com.rusefi.ui.llm.ChatGptClient.*;

/**
 * OpenAI Responses API with an API key, billed to the API account rather than a ChatGPT plan. The history is already
 * in this API's format ({@code [tag:llm_canonical_history]}), so it is sent as it is.
 */
@SuppressWarnings("unchecked") // json-simple exposes raw collections.
final class OpenAiResponsesBackend implements LlmBackend {
    static final String SERVICE = "OpenAI";
    private final ApiConnection connection;
    private final ApiHttp.Http http;

    OpenAiResponsesBackend(ApiConnection connection, ApiHttp.Http http) {
        this.connection = connection;
        this.http = http;
    }

    private ApiHttp.Request request(String method, String path, String body) {
        return new ApiHttp.Request(method, connection.baseUrl + path, body, SERVICE)
                .header("Authorization", "Bearer " + connection.apiKey);
    }

    @Override public List<Model> models(Cancellation cancellation) throws Exception {
        JSONObject result = ApiHttp.json(http, request("GET", "/models", null), cancellation);
        if (!(result.get("data") instanceof JSONArray)) {
            throw new IOException(SERVICE + " returned an unsupported model list.");
        }
        List<JSONObject> chat = new ArrayList<>();
        for (Object item : (JSONArray) result.get("data")) {
            if (item instanceof JSONObject && isChatModel(string((JSONObject) item, "id"))) { chat.add((JSONObject) item); }
        }
        // newest first
        chat.sort((left, right) -> Long.compare(created(right), created(left)));
        List<Model> models = new ArrayList<>();
        for (JSONObject model : chat) {
            models.add(new Model(string(model, "id"), string(model, "id")));
        }
        return models;
    }

    private static long created(JSONObject model) {
        return model.get("created") instanceof Number ? ((Number) model.get("created")).longValue() : 0;
    }

    /** Text models that the Responses API can run with tools; the list also holds audio, image and embedding models. */
    static boolean isChatModel(String id) {
        String lower = id.toLowerCase(Locale.ROOT);
        if (!(lower.startsWith("gpt-") || lower.startsWith("chatgpt-") || lower.matches("o\\d.*"))) { return false; }
        for (String other : new String[]{"audio", "realtime", "tts", "transcribe", "image", "embedding", "search",
                "moderation", "instruct"}) {
            if (lower.contains(other)) { return false; }
        }
        return true;
    }

    @Override public Response respond(String model, JSONArray history, JSONArray tools, String instructions,
                                      Consumer<String> delta, Cancellation cancellation) throws Exception {
        JSONObject body = requestBody(model, history, tools, instructions);
        try (Reader reader = http.request(request("POST", "/responses", body.toJSONString())
                .header("Accept", "text/event-stream"), cancellation)) {
            Response response = readResponse(reader, delta, cancellation, SERVICE);
            if (response.output == null || response.output.isEmpty()) {
                throw new IOException(SERVICE + " completed without a reply.");
            }
            return response;
        }
    }

    static JSONObject requestBody(String model, JSONArray history, JSONArray tools, String instructions) {
        JSONArray input = new JSONArray();
        for (Object item : history) {
            // with store=false a reasoning item is only usable with its encrypted content
            if (item instanceof JSONObject && "reasoning".equals(((JSONObject) item).get("type"))
                    && string((JSONObject) item, "encrypted_content").isEmpty()) {
                continue;
            }
            input.add(item);
        }
        JSONObject body = object("model", model, "input", input, "store", false, "stream", true,
                "tools", tools, "parallel_tool_calls", false, "instructions", instructions);
        JSONArray include = new JSONArray();
        include.add("reasoning.encrypted_content");
        body.put("include", include);
        return body;
    }
}
