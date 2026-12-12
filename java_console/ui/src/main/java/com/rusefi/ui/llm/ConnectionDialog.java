package com.rusefi.ui.llm;

import com.formdev.flatlaf.FlatClientProperties;
import com.rusefi.ui.widgets.JoinedButtons;

import javax.swing.*;
import java.awt.*;
import java.awt.event.KeyEvent;
import java.io.IOException;
import java.net.URI;

/**
 * Adds or edits an API connection: provider, name, key, server address, model names and Ollama's context window,
 * each shown only for the providers that use it. Returns validated settings; the provider check happens later on
 * the worker, see {@link ChatGptClient#saveApiConnection}.
 */
final class ConnectionDialog {
    /** The form; shown in a dialog by {@link #show}, package-private so tests can use it without a window. */
    final JPanel content = new JPanel(new BorderLayout());
    private final String title;
    private JDialog dialog;
    private final JComboBox<LlmProvider> provider = new JComboBox<>(LlmProvider.apiProviders());
    private final JTextArea about = paragraph();
    private final JButton setupPage = new JButton();
    private final JTextField name = new JTextField(28);
    private final JLabel keyLabel = new JLabel("API key");
    private final JPasswordField key = new JPasswordField(28);
    private final JLabel keyHint = hint("");
    private final JLabel urlLabel = new JLabel("Server address");
    private final JTextField url = new JTextField(28);
    private final JLabel modelsLabel = new JLabel("Model names");
    private final JTextField models = new JTextField(28);
    private final JLabel modelsHint = hint("Optional, comma-separated; for servers that cannot list their models");
    private final JLabel contextLabel = new JLabel("Context window");
    private final JSpinner context = new JSpinner(new SpinnerNumberModel(ApiConnection.DEFAULT_OLLAMA_CONTEXT, 2048, 1048576, 4096));
    private final JLabel contextHint = hint("Tokens; larger windows hold longer conversations but need more memory");
    private final JLabel error = new JLabel(" ");
    private final JButton connect = new JButton();
    private final ChatGptClient.Account editing;
    /** What {@link #accept} validated; null until then. */
    ApiConnection result;
    private LlmProvider shown;

    /**
     * @param editing the connection to change, or null to add one
     * @return the settings, with an empty key when an edit keeps the saved key; null when cancelled
     */
    static ApiConnection show(Component parent, ChatGptClient.Account editing) {
        ConnectionDialog form = new ConnectionDialog(editing);
        Window owner = parent == null ? null : SwingUtilities.getWindowAncestor(parent);
        form.dialog = new JDialog(owner, form.title, Dialog.ModalityType.APPLICATION_MODAL);
        form.dialog.setDefaultCloseOperation(WindowConstants.DISPOSE_ON_CLOSE);
        form.dialog.setContentPane(form.content);
        form.dialog.getRootPane().setDefaultButton(form.connect);
        form.dialog.getRootPane().registerKeyboardAction(e -> form.close(),
                KeyStroke.getKeyStroke(KeyEvent.VK_ESCAPE, 0), JComponent.WHEN_IN_FOCUSED_WINDOW);
        form.dialog.pack();
        form.dialog.setResizable(false);
        form.dialog.setLocationRelativeTo(parent);
        form.dialog.setVisible(true);
        return form.result;
    }

    ConnectionDialog(ChatGptClient.Account editing) {
        this.editing = editing;
        title = editing == null ? "Connect an AI provider" : "Edit connection";

        JPanel form = new JPanel(new GridBagLayout());
        form.setBorder(BorderFactory.createEmptyBorder(16, 18, 8, 18));
        int row = 0;
        row = addRow(form, row, new JLabel("Provider"), provider, null);
        GridBagConstraints wide = constraints(1, row++);
        form.add(about, wide);
        // a link under the description, flush with it
        setupPage.putClientProperty("JButton.buttonType", "borderless");
        setupPage.setBorder(BorderFactory.createEmptyBorder(2, 0, 4, 0));
        setupPage.setContentAreaFilled(false);
        setupPage.setHorizontalAlignment(SwingConstants.LEFT);
        setupPage.setCursor(Cursor.getPredefinedCursor(Cursor.HAND_CURSOR));
        Color link = UIManager.getColor("Component.linkColor");
        if (link != null) { setupPage.setForeground(link); }
        setupPage.addActionListener(e -> openSetupPage());
        form.add(setupPage, constraints(1, row++));
        row = addRow(form, row, new JLabel("Name"), name, null);
        row = addRow(form, row, keyLabel, key, keyHint);
        row = addRow(form, row, urlLabel, url, null);
        row = addRow(form, row, modelsLabel, models, modelsHint);
        row = addRow(form, row, contextLabel, context, contextHint);
        error.setForeground(UIManager.getColor("Component.error.focusedBorderColor") != null
                ? UIManager.getColor("Component.error.focusedBorderColor") : Color.RED.darker());
        form.add(error, constraints(1, row));

        key.putClientProperty(FlatClientProperties.STYLE, "showRevealButton: true");
        provider.addActionListener(e -> providerChanged());
        if (editing != null) {
            ApiConnection settings = editing.settings;
            provider.setSelectedItem(settings.provider);
            provider.setEnabled(false);
            name.setText(settings.name);
            url.setText(settings.baseUrl);
            models.setText(String.join(", ", settings.models));
            if (settings.contextLength > 0) { context.setValue(settings.contextLength); }
        }
        providerChanged();

        connect.setText(editing == null ? "Connect" : "Save");
        connect.putClientProperty(FlatClientProperties.STYLE_CLASS, "primary");
        connect.addActionListener(e -> accept());
        JButton cancel = new JButton("Cancel");
        cancel.addActionListener(e -> close());
        JPanel buttons = new JPanel(new FlowLayout(FlowLayout.RIGHT, JoinedButtons.ROW_GAP, 0));
        buttons.setBorder(BorderFactory.createEmptyBorder(4, 18, 16, 18));
        buttons.add(cancel);
        buttons.add(connect);
        content.add(form, BorderLayout.CENTER);
        content.add(buttons, BorderLayout.SOUTH);
    }

    private void providerChanged() {
        LlmProvider selected = (LlmProvider) provider.getSelectedItem();
        // a name the user did not change follows the provider
        if (shown == null ? name.getText().trim().isEmpty() : name.getText().trim().equals(shown.displayName)) {
            name.setText(selected.displayName);
        }
        String typedUrl = url.getText().trim();
        if (selected.baseUrlEditable && (typedUrl.isEmpty()
                || (shown != null && shown.defaultBaseUrl != null && typedUrl.equals(shown.defaultBaseUrl)))) {
            url.setText(selected.defaultBaseUrl == null ? "" : selected.defaultBaseUrl);
        }
        shown = selected;
        about.setText(describe(selected));
        setupPage.setText(selected.setupPage == null ? "" : selected == LlmProvider.OLLAMA ? "Download Ollama..." : "Get an API key...");
        setupPage.setVisible(selected.setupPage != null);
        boolean usesKey = selected.keyMode != LlmProvider.KeyMode.NONE;
        keyLabel.setVisible(usesKey);
        key.setVisible(usesKey);
        boolean hasKey = editing != null && editing.connected && selected.keyMode == LlmProvider.KeyMode.REQUIRED;
        keyHint.setText(hasKey ? "Leave empty to keep the saved key" : selected.keyMode == LlmProvider.KeyMode.OPTIONAL
                ? "Optional; only if the server requires one" : "Saved only on this computer, readable by your user account");
        keyHint.setVisible(usesKey);
        urlLabel.setVisible(selected.baseUrlEditable);
        url.setVisible(selected.baseUrlEditable);
        boolean typedModels = selected == LlmProvider.OPENAI_COMPATIBLE;
        modelsLabel.setVisible(typedModels);
        models.setVisible(typedModels);
        modelsHint.setVisible(typedModels);
        boolean ollama = selected == LlmProvider.OLLAMA;
        contextLabel.setVisible(ollama);
        context.setVisible(ollama);
        contextHint.setVisible(ollama);
        error.setText(" ");
        repack();
    }

    static String describe(LlmProvider provider) {
        switch (provider) {
            case ANTHROPIC:
                return "Claude with an API key from the Claude Console. Usage is billed to that API account, "
                        + "separately from a Claude.ai subscription.";
            case GEMINI:
                return "Gemini with an API key from Google AI Studio. Usage follows that key's free tier or billing.";
            case OPENAI:
                return "OpenAI models with an API key, billed to the API account. To use a ChatGPT plan instead, "
                        + "choose Continue with ChatGPT.";
            case OLLAMA:
                return "Models running on your computer or network with Ollama; conversations stay on that server. "
                        + "Choose a model with tool support, such as qwen3, llama3.1 or mistral-small.";
            case OPENAI_COMPATIBLE:
                return "Any server with an OpenAI-compatible Chat Completions API, such as LM Studio, vLLM, llama.cpp "
                        + "or OpenRouter. Enter its address including /v1. The model must support tool calls.";
            default:
                return "";
        }
    }

    /** Validates the form; on success sets {@link #result} and closes. */
    void accept() {
        LlmProvider selected = (LlmProvider) provider.getSelectedItem();
        try {
            String typedKey = new String(key.getPassword());
            boolean keepsKey = editing != null && editing.connected && typedKey.trim().isEmpty();
            if (selected.keyMode == LlmProvider.KeyMode.REQUIRED && typedKey.trim().isEmpty() && !keepsKey) {
                throw new IOException("Enter the API key.");
            }
            result = ApiConnection.create(selected, name.getText(), url.getText(), models.getText(),
                    ((Number) context.getValue()).intValue(), typedKey);
            close();
        } catch (IOException e) {
            error.setText(e.getMessage());
            repack();
        }
    }

    /** The validation message shown under the fields; package-private for tests. */
    String errorForTest() { return error.getText().trim(); }

    private void close() {
        if (dialog != null) { dialog.dispose(); }
    }

    private void repack() {
        if (dialog != null) { dialog.pack(); }
    }

    private void openSetupPage() {
        LlmProvider selected = (LlmProvider) provider.getSelectedItem();
        try {
            if (selected.setupPage != null && Desktop.isDesktopSupported()) { Desktop.getDesktop().browse(URI.create(selected.setupPage)); }
        } catch (Exception ignored) {
            error.setText("Open " + selected.setupPage + " in your browser.");
        }
    }

    private static int addRow(JPanel form, int row, JLabel label, JComponent field, JLabel hint) {
        label.setLabelFor(field);
        GridBagConstraints left = new GridBagConstraints();
        left.gridx = 0;
        left.gridy = row;
        left.anchor = GridBagConstraints.WEST;
        left.insets = new Insets(6, 0, 0, 12);
        form.add(label, left);
        GridBagConstraints right = constraints(1, row);
        right.insets = new Insets(6, 0, 0, 0);
        form.add(field, right);
        if (hint == null) { return row + 1; }
        form.add(hint, constraints(1, row + 1));
        return row + 2;
    }

    private static GridBagConstraints constraints(int x, int y) {
        GridBagConstraints c = new GridBagConstraints();
        c.gridx = x;
        c.gridy = y;
        c.anchor = GridBagConstraints.WEST;
        c.fill = GridBagConstraints.HORIZONTAL;
        c.weightx = 1;
        c.insets = new Insets(2, 0, 0, 0);
        return c;
    }

    private static JLabel hint(String text) {
        JLabel label = new JLabel(text);
        label.setForeground(UIManager.getColor("Label.disabledForeground"));
        Font font = UIManager.getFont("Label.font");
        if (font != null) { label.setFont(font.deriveFont(font.getSize2D() - 1)); }
        return label;
    }

    private static JTextArea paragraph() {
        JTextArea area = new JTextArea(3, 28);
        area.setEditable(false);
        area.setFocusable(false);
        area.setLineWrap(true);
        area.setWrapStyleWord(true);
        area.setOpaque(false);
        area.setBorder(BorderFactory.createEmptyBorder(4, 0, 0, 0));
        area.setFont(UIManager.getFont("Label.font"));
        area.setForeground(UIManager.getColor("Label.disabledForeground"));
        return area;
    }
}
