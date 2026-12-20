package llmflow

import (
	"context"
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel/attribute"
	sdk "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	otel "go.opentelemetry.io/otel/trace"
	"trpc.group/trpc-go/trpc-agent-go/agent"
	"trpc.group/trpc-go/trpc-agent-go/event"
	"trpc.group/trpc-go/trpc-agent-go/internal/flow"
	"trpc.group/trpc-go/trpc-agent-go/model"
	sem "trpc.group/trpc-go/trpc-agent-go/telemetry/semconv/trace"
	"trpc.group/trpc-go/trpc-agent-go/telemetry/trace"
)

// This fixture runs just one synchronous chunk processor per trace. Its
// active scope is an independent witness, even if two same-name parents swap.
// This rule is deliberately local to this fixture, not an OTel invariant.
type scopeWitness struct {
	tracetest.SpanRecorder
	mu       sync.Mutex
	active   map[otel.TraceID]map[string]otel.SpanID
	expected map[scopeKey]otel.SpanID
}

type scopeKey struct {
	trace otel.TraceID
	span  otel.SpanID
}

var expectedStage = map[string]string{
	latencySpanGenerateContent: latencySpanCallLLM,
	latencySpanStreamResponses: latencySpanCallLLM,
	latencySpanProcessResponse: latencySpanStreamResponses,
	latencySpanAfterModel:      latencySpanProcessResponse,
	latencySpanEmitResponse:    latencySpanProcessResponse,
	latencySpanPostprocess:     latencySpanProcessResponse,
}

func (w *scopeWitness) OnStart(_ context.Context, s sdk.ReadWriteSpan) {
	w.mu.Lock()
	defer w.mu.Unlock()
	tid, id := s.SpanContext().TraceID(), s.SpanContext().SpanID()
	if w.active[tid] == nil {
		w.active[tid] = make(map[string]otel.SpanID)
	}
	if stage, ok := expectedStage[s.Name()]; ok {
		w.expected[scopeKey{tid, id}] = w.active[tid][stage]
	}
	w.active[tid][s.Name()] = id
}

func (w *scopeWitness) OnEnd(s sdk.ReadOnlySpan) {
	w.mu.Lock()
	defer w.mu.Unlock()
	delete(w.active[s.SpanContext().TraceID()], s.Name())
}

type callFacts struct {
	id     string
	tokens int64
}

func checkScopes(ss tracetest.SpanStubs, w *scopeWitness, calls map[otel.TraceID]callFacts) error {
	seen := map[scopeKey]bool{}
	chats := map[otel.TraceID]bool{}
	names := map[scopeKey]string{}
	for _, s := range ss {
		names[scopeKey{s.SpanContext.TraceID(), s.SpanContext.SpanID()}] = s.Name
	}
	for _, s := range ss {
		key := scopeKey{s.SpanContext.TraceID(), s.SpanContext.SpanID()}
		call, known := calls[key.trace]
		if !known || seen[key] {
			return fmt.Errorf("unexpected or repeated span %s/%s", key.trace, key.span)
		}
		seen[key] = true
		if parent, ok := w.expected[key]; ok {
			actual := s.Parent.SpanID()
			if !parent.IsValid() || actual != parent ||
				s.Parent.TraceID() != key.trace ||
				names[scopeKey{key.trace, parent}] != expectedStage[s.Name] {
				return fmt.Errorf("%s %s %s expected %s %s, got %s %s",
					call.id, s.Name, key.span, expectedStage[s.Name], parent,
					names[scopeKey{key.trace, actual}], actual)
			}
		}
		attrs := attribute.NewSet(s.Attributes...)
		op, _ := attrs.Value(sem.KeyGenAIOperationName)
		if op.AsString() == "chat" {
			inv, _ := attrs.Value(sem.KeyInvocationID)
			tokens, _ := attrs.Value(sem.KeyGenAIUsageTotalTokens)
			if chats[key.trace] || inv.AsString() != call.id || tokens.AsInt64() != call.tokens {
				return fmt.Errorf("%s expected one chat with %d tokens, got invocation %s and %d tokens",
					call.id, call.tokens, inv.AsString(), tokens.AsInt64())
			}
			chats[key.trace] = true
		}
	}
	for key := range w.expected {
		if !seen[key] {
			return fmt.Errorf("missing span %s/%s", key.trace, key.span)
		}
	}
	for tid, call := range calls {
		if !chats[tid] {
			return fmt.Errorf("%s missing chat", call.id)
		}
	}
	return nil
}

func TestTwoStreamsOffline(t *testing.T) {
	w := &scopeWitness{
		active:   make(map[otel.TraceID]map[string]otel.SpanID),
		expected: make(map[scopeKey]otel.SpanID),
	}
	exp := tracetest.NewInMemoryExporter()
	tp := sdk.NewTracerProvider(sdk.WithSpanProcessor(w), sdk.WithSyncer(exp))
	old, oldTP := trace.Tracer, trace.TracerProvider
	trace.TracerProvider, trace.Tracer = tp, tp.Tracer("synthetic")
	defer func() {
		trace.Tracer, trace.TracerProvider = old, oldTP
		_ = tp.Shutdown(context.Background())
	}()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	ready, start := make(chan struct{}, 2), make(chan struct{})
	facts := map[otel.TraceID]callFacts{}
	done := make(chan error, 2)
	for i := 0; i < 2; i++ {
		c, root := trace.Tracer.Start(ctx, "root")
		fact := callFacts{fmt.Sprintf("stream-%d", i), int64(11 + i)}
		facts[root.SpanContext().TraceID()] = fact
		go func(ctx context.Context, root otel.Span, fact callFacts) {
			cb := model.NewCallbacks().RegisterAfterModel(
				func(c context.Context, a *model.AfterModelArgs) (*model.AfterModelResult, error) {
					if a.Response.IsPartial {
						ready <- struct{}{}
						select {
						case <-start:
						case <-c.Done():
							return nil, c.Err()
						}
					}
					return nil, nil
				},
			)
			msg := model.Message{
				Role: model.RoleAssistant,
				ToolCalls: []model.ToolCall{{
					ID: "same", Function: model.FunctionDefinitionParam{Name: "lookup"},
				}},
			}
			responses := []*model.Response{
				{IsPartial: true, Choices: []model.Choice{{Delta: msg}}, Usage: &model.Usage{TotalTokens: 3}},
				{Done: true, Choices: []model.Choice{{Message: msg}}, Usage: &model.Usage{TotalTokens: int(fact.tokens)}},
			}
			inv := agent.NewInvocation(
				agent.WithInvocationID(fact.id),
				agent.WithInvocationRunOptions(agent.RunOptions{LatencyDiagnosticsEnabled: true}),
				agent.WithInvocationModel(&mockModel{responses: responses}),
			)
			f := New([]flow.RequestProcessor{&seedMessagesRequestProcessor{
				messages: []model.Message{model.NewUserMessage("test")},
			}}, nil, Options{ModelCallbacks: cb})
			_, err := f.runOneStep(ctx, inv, make(chan *event.Event, 8))
			root.End()
			done <- err
		}(c, root, fact)
	}
	for i := 0; i < 2; i++ {
		select {
		case <-ready:
		case <-ctx.Done():
		}
	}
	close(start)
	errs := []error{<-done, <-done}
	require.NoError(t, ctx.Err())
	for _, err := range errs {
		require.NoError(t, err)
	}
	ss := exp.GetSpans()
	// Two call stages and four stages per chunk on each of two streams.
	perTrace := make(map[otel.TraceID]int)
	for k := range w.expected {
		perTrace[k.trace]++
	}
	for traceID := range facts {
		require.Equal(t, 2+4*2, perTrace[traceID])
	}
	require.NoError(t, checkScopes(ss, w, facts))

	// Swapping equal-name sibling parents preserves all counts and fanout.
	var emit []int
	for i, s := range ss {
		if s.Name == latencySpanEmitResponse && (len(emit) == 0 || s.SpanContext.TraceID() == ss[emit[0]].SpanContext.TraceID()) {
			emit = append(emit, i)
		}
	}
	require.Len(t, emit, 2)
	a, b := emit[0], emit[1]
	dropped := append(tracetest.SpanStubs{}, ss[:a]...)
	dropped = append(dropped, ss[a+1:]...)
	require.ErrorContains(t, checkScopes(dropped, w, facts), "missing span")
	require.ErrorContains(t, checkScopes(append(ss, ss[a]), w, facts), "repeated span")
	for i, j := 0, len(ss)-1; i < j; i, j = i+1, j-1 {
		ss[i], ss[j] = ss[j], ss[i]
	}
	require.NoError(t, checkScopes(ss, w, facts))
	a, b = len(ss)-1-a, len(ss)-1-b
	ss[a].Parent, ss[b].Parent = ss[b].Parent, ss[a].Parent
	err := checkScopes(ss, w, facts)
	require.ErrorContains(t, err, "expected llmflow.response.process")
	t.Logf("detected same-shape swap: %v", err)
}
