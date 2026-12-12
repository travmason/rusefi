package com.rusefi.ui.llm;

import org.json.simple.JSONArray;
import org.json.simple.JSONObject;

import java.io.IOException;
import java.io.Reader;
import java.net.URLEncoder;
import java.util.*;
import java.util.function.Consumer;

import static com.rusefi.ui.llm.ChatGptClient.*;

/**
 * Google Gemini API (generativelanguage) with an API key: streamed replies and function calling. Gemini signs its
 * function calls with opaque thought signatures that must be sent back unchanged; they are kept on the history items
 * as {@code gemini_thought_signature}.
 */
@SuppressWarnings("unchecked") // json-simple exposes raw collections.
final class GeminiBackend implements LlmBackend {
    static final String SERVICE = "Google Gemini";
    static final String SIGNATURE = "gemini_thought_signature";
    /** Set on a function call whose ID Gemini assigned, so the ID goes back with it and its result. */
    static final String HAS_ID = "gemini_has_id";
    /** Schema keywords Gemini's function declarations accept; others (additionalProperties, ...) are refused. */
    private static final Set<String> SCHEMA_KEYS = new HashSet<>(Arrays.asList("type", "format", "title", "description",
            "nullable", "enum", "items", "properties", "required", "minItems", "maxItems", "minimum", "maximum",
            "minLength", "maxLength", "anyOf"));
    private final ApiConnection connection;
    private final ApiHttp.Http http;

    GeminiBackend(ApiConnection connection, ApiHttp.Http http) {
        this.connection = connection;
        this.http = http;
    }

    private ApiHttp.Request request(String method, String path, String body) {
        return new ApiHttp.Request(method, connection.baseUrl + path, body, SERVICE)
                .header("x-goog-api-key", connection.apiKey);
    }

    @Override public List<Model> models(Cancellation cancellation) throws Exception {
        List<Model> models = new ArrayList<>();
        String page = "";
        for (int pages = 0; pages < 5; pages++) {
            JSONObject result = ApiHttp.json(http, request("GET", "/models?pageSize=1000"
                    + (page.isEmpty() ? "" : "&pageToken=" + URLEncoder.encode(page, "UTF-8")), null), cancellation);
            if (!(result.get("models") instanceof JSONArray)) {
                throw new IOException(SERVICE + " returned an unsupported model list.");
            }
            for (Object item : (JSONArray) result.get("models")) {
                if (!(item instanceof JSONObject)) { continue; }
                JSONObject model = (JSONObject) item;
                String slug = string(model, "name").replaceFirst("^models/", "");
                Object methods = model.get("supportedGenerationMethods");
                if (isChatModel(slug) && methods instanceof JSONArray && ((JSONArray) methods).contains("generateContent")) {
                    String name = string(model, "displayName");
                    models.add(new Model(slug, name.isEmpty() ? slug : name));
                }
            }
            page = string(result, "nextPageToken");
            if (page.isEmpty()) { break; }
        }
        // newest generation first: "gemini-3..." before "gemini-2.5..."
        models.sort((left, right) -> right.slug.compareTo(left.slug));
        return models;
    }

    static boolean isChatModel(String slug) {
        String lower = slug.toLowerCase(Locale.ROOT);
        if (!lower.startsWith("gemini") || !slug.matches("[A-Za-z0-9._-]+")) { return false; }
        for (String other : new String[]{"embedding", "image", "tts", "live", "audio", "aqa", "robotics", "computer-use"}) {
            if (lower.contains(other)) { return false; }
        }
        return true;
    }

    @Override public Response respond(String model, JSONArray history, JSONArray tools, String instructions,
                                      Consumer<String> delta, Cancellation cancellation) throws Exception {
        if (!model.matches("[A-Za-z0-9._-]+")) { throw new IOException("Choose a Gemini model from the list."); }
        JSONObject body = requestBody(history, tools, instructions);
        try (Reader reader = http.request(request("POST", "/models/" + model + ":streamGenerateContent?alt=sse",
                body.toJSONString()), cancellation)) {
            return readStream(reader, delta, cancellation);
        }
    }

    static JSONObject requestBody(JSONArray history, JSONArray tools, String instructions) throws IOException {
        JSONArray parts = new JSONArray();
        parts.add(object("text", instructions));
        JSONObject body = object("systemInstruction", object("parts", parts), "contents", contents(history));
        JSONArray declarations = new JSONArray();
        for (Object item : tools) {
            JSONObject tool = (JSONObject) item;
            JSONObject declaration = object("name", LlmBackend.toolName(tool), "description", string(tool, "description"));
            JSONObject parameters = schema(LlmBackend.toolParameters(tool));
            // an object without properties is refused; a function without parameters simply omits them
            if (parameters.get("properties") instanceof JSONObject && !((JSONObject) parameters.get("properties")).isEmpty()) {
                declaration.put("parameters", parameters);
            }
            declarations.add(declaration);
        }
        if (!declarations.isEmpty()) {
            JSONArray toolList = new JSONArray();
            toolList.add(object("functionDeclarations", declarations));
            body.put("tools", toolList);
        }
        return body;
    }

    /** A JSON schema reduced to what Gemini accepts. */
    static JSONObject schema(JSONObject source) {
        JSONObject result = new JSONObject();
        for (Object key : source.keySet()) {
            if (!SCHEMA_KEYS.contains(key)) { continue; }
            Object value = source.get(key);
            if ("type".equals(key) && value instanceof JSONArray) {
                // ["string", "null"] becomes a nullable string
                for (Object type : (JSONArray) value) {
                    if ("null".equals(type)) { result.put("nullable", true); } else if (!result.containsKey("type")) { result.put("type", type); }
                }
            } else if ("properties".equals(key) && value instanceof JSONObject) {
                JSONObject properties = new JSONObject();
                for (Object name : ((JSONObject) value).keySet()) {
                    Object property = ((JSONObject) value).get(name);
                    if (property instanceof JSONObject) { properties.put(name, schema((JSONObject) property)); }
                }
                result.put("properties", properties);
            } else if ("items".equals(key) && value instanceof JSONObject) {
                result.put("items", schema((JSONObject) value));
            } else if ("anyOf".equals(key) && value instanceof JSONArray) {
                JSONArray options = new JSONArray();
                for (Object option : (JSONArray) value) {
                    if (option instanceof JSONObject) { options.add(schema((JSONObject) option)); }
                }
                result.put("anyOf", options);
            } else {
                result.put(key, value);
            }
        }
        // Gemini only accepts enums of strings
        if (result.get("enum") instanceof JSONArray) {
            for (Object value : (JSONArray) result.get("enum")) {
                if (!(value instanceof String)) {
                    result.remove("enum");
                    break;
                }
            }
        }
        if (result.get("required") instanceof JSONArray && ((JSONArray) result.get("required")).isEmpty()) {
            result.remove("required");
        }
        return result;
    }

    /** {@code [tag:llm_canonical_history]} items as Gemini contents, same-role neighbours merged. */
    static JSONArray contents(JSONArray history) throws IOException {
        JSONArray contents = new JSONArray();
        Map<String, JSONObject> calls = new HashMap<>();
        for (Object item : history) {
            JSONObject object = item instanceof JSONObject ? (JSONObject) item : null;
            switch (LlmBackend.kind(item)) {
                case USER: {
                    JSONArray parts = new JSONArray();
                    String text = LlmBackend.text(object);
                    if (!text.isEmpty()) { parts.add(object("text", text)); }
                    for (Object url : LlmBackend.images(object)) {
                        String[] image = LlmBackend.dataUrl((String) url);
                        parts.add(object("inlineData", object("mimeType", image[0], "data", image[1])));
                    }
                    append(contents, "user", parts);
                    break;
                }
                case ASSISTANT: {
                    String text = LlmBackend.text(object);
                    JSONObject part = object("text", text);
                    if (!string(object, SIGNATURE).isEmpty()) { part.put("thoughtSignature", object.get(SIGNATURE)); }
                    if (!text.isEmpty() || part.containsKey("thoughtSignature")) {
                        JSONArray parts = new JSONArray();
                        parts.add(part);
                        append(contents, "model", parts);
                    }
                    break;
                }
                case FUNCTION_CALL: {
                    calls.put(string(object, "call_id"), object);
                    JSONObject call = object("name", string(object, "name"), "args", LlmBackend.argumentsObject(object));
                    if (Boolean.TRUE.equals(object.get(HAS_ID))) { call.put("id", string(object, "call_id")); }
                    JSONObject part = object("functionCall", call);
                    if (!string(object, SIGNATURE).isEmpty()) { part.put("thoughtSignature", object.get(SIGNATURE)); }
                    JSONArray parts = new JSONArray();
                    parts.add(part);
                    append(contents, "model", parts);
                    break;
                }
                case FUNCTION_OUTPUT: {
                    JSONObject call = calls.get(string(object, "call_id"));
                    if (call == null) { throw new IOException("A tool result has no matching tool call."); }
                    JSONObject response = object("name", string(call, "name"),
                            "response", LlmBackend.outputObject(string(object, "output")));
                    if (Boolean.TRUE.equals(call.get(HAS_ID))) { response.put("id", string(call, "call_id")); }
                    JSONArray parts = new JSONArray();
                    parts.add(object("functionResponse", response));
                    append(contents, "user", parts);
                    break;
                }
                default:
                    break;
            }
        }
        return contents;
    }

    private static void append(JSONArray contents, String role, JSONArray parts) {
        if (parts.isEmpty()) { return; }
        JSONObject last = contents.isEmpty() ? null : (JSONObject) contents.get(contents.size() - 1);
        if (last != null && role.equals(last.get("role"))) {
            ((JSONArray) last.get("parts")).addAll(parts);
        } else {
            contents.add(object("role", role, "parts", parts));
        }
    }

    /** Reads one streamed reply into {@code [tag:llm_canonical_history]} items; package-private for tests. */
    static Response readStream(Reader reader, Consumer<String> delta, Cancellation cancellation) throws Exception {
        TextCollector text = new TextCollector(delta, SERVICE);
        OutputBuilder output = new OutputBuilder(SERVICE);
        String[] textSignature = {""};
        LlmBackend.readEvents(reader, SERVICE, cancellation, (event, data) -> {
            JSONObject json = parseObject(data);
            if (json.get("error") instanceof JSONObject) {
                String message = string((JSONObject) json.get("error"), "message");
                throw new IOException(SERVICE + " reply failed" + (message.isEmpty() ? "" : ": " + LlmBackend.shorten(message))
                        + "; the partial reply was not saved.");
            }
            JSONObject feedback = json.get("promptFeedback") instanceof JSONObject ? (JSONObject) json.get("promptFeedback") : null;
            if (feedback != null && !string(feedback, "blockReason").isEmpty()) {
                throw new IOException(SERVICE + " declined the request (" + string(feedback, "blockReason") + ").");
            }
            if (!(json.get("candidates") instanceof JSONArray) || ((JSONArray) json.get("candidates")).isEmpty()) {
                return false;
            }
            JSONObject candidate = (JSONObject) ((JSONArray) json.get("candidates")).get(0);
            JSONObject content = candidate.get("content") instanceof JSONObject ? (JSONObject) candidate.get("content") : new JSONObject();
            if (content.get("parts") instanceof JSONArray) {
                for (Object item : (JSONArray) content.get("parts")) {
                    if (!(item instanceof JSONObject)) { continue; }
                    JSONObject part = (JSONObject) item;
                    if (Boolean.TRUE.equals(part.get("thought"))) { continue; }
                    String signature = string(part, "thoughtSignature");
                    if (part.get("functionCall") instanceof JSONObject) {
                        flush(output, text, textSignature);
                        JSONObject call = (JSONObject) part.get("functionCall");
                        String id = string(call, "id");
                        Object args = call.get("args") instanceof JSONObject ? call.get("args") : new JSONObject();
                        JSONObject functionCall = LlmBackend.functionCall(id.isEmpty() ? LlmBackend.newCallId("gemini_") : id,
                                string(call, "name"), ((JSONObject) args).toJSONString());
                        if (!id.isEmpty()) { functionCall.put(HAS_ID, true); }
                        if (!signature.isEmpty()) { functionCall.put(SIGNATURE, signature); }
                        output.add(functionCall);
                    } else {
                        text.add(string(part, "text"));
                        if (!signature.isEmpty()) { textSignature[0] = signature; }
                    }
                }
            }
            String finish = string(candidate, "finishReason");
            if (finish.isEmpty()) { return false; }
            if ("MAX_TOKENS".equals(finish)) {
                throw new IOException(SERVICE + " reply reached its length limit; the partial reply was not saved. Ask a narrower question.");
            }
            if (!"STOP".equals(finish)) {
                throw new IOException(SERVICE + " stopped the reply (" + finish + "); the partial reply was not saved.");
            }
            return true;
        });
        flush(output, text, textSignature);
        if (output.items.isEmpty()) {
            throw new IOException(SERVICE + " completed without a reply.");
        }
        return new Response(text.all(), output.items);
    }

    private static void flush(OutputBuilder output, TextCollector text, String[] signature) throws IOException {
        String pending = text.take();
        if (pending.isEmpty() && signature[0].isEmpty()) { return; }
        JSONObject message = LlmBackend.assistantMessage(pending);
        if (!signature[0].isEmpty()) { message.put(SIGNATURE, signature[0]); }
        signature[0] = "";
        output.add(message);
    }
}
