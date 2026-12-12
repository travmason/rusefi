package com.rusefi.ui.llm;

import java.io.Reader;
import java.io.StringReader;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Deque;
import java.util.List;
import java.util.function.Function;

/**
 * API-connection HTTP for tests: replies come from a queue (a body string, or an exception to throw) or from a
 * responder, and every request is recorded.
 */
final class FakeApiHttp implements ApiHttp.Http {
    final List<ApiHttp.Request> requests = Collections.synchronizedList(new ArrayList<>());
    final Deque<Object> replies = new ArrayDeque<>();
    volatile Function<ApiHttp.Request, Object> responder;

    @Override public Reader request(ApiHttp.Request request, ChatGptClient.Cancellation cancellation) throws Exception {
        cancellation.check();
        requests.add(request);
        Object reply;
        synchronized (replies) {
            reply = responder != null ? responder.apply(request) : replies.poll();
        }
        if (reply == null) { throw new AssertionError("Unexpected request " + request.method + " " + request.url); }
        if (reply instanceof Exception) { throw (Exception) reply; }
        return new StringReader((String) reply);
    }

    ApiHttp.Request last() {
        return requests.get(requests.size() - 1);
    }
}
