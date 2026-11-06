FROM golang:1.23-alpine AS build
WORKDIR /src
COPY main.go .
RUN CGO_ENABLED=0 GOOS=linux go build -trimpath -ldflags='-s -w' -o /out/heavy-api main.go

FROM alpine:3.20
RUN adduser -D -u 10001 appuser
COPY --from=build /out/heavy-api /usr/local/bin/heavy-api
USER appuser
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/heavy-api"]
